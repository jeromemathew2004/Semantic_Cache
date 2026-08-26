# Similarity Indexing

> Part of [Future Work](README.md). Design only — none of this is implemented.

## Current state

`Cache.lookup` in `app/cache.py` does a linear scan:

```python
for key, entry in self._store.items():
    similarity = cosine_similarity(query_embedding, entry.embedding)
    if similarity > best_similarity:
        ...
```

This is O(n) per lookup with a Python-level function call and a separate
`np.dot` / `np.linalg.norm` pair per entry. It is exact — it always finds the
true nearest neighbour — and it was the right call for v1 (`../decisions.md`
records brute force as an explicit v1 scope boundary).

Two observations about the current code before reaching for an index:

1. **The loop is the slow part, not the maths.** Rewriting the scan as a single
   matrix operation — keep all embeddings in one contiguous
   `np.ndarray` of shape `(n, 384)` and compute `matrix @ query` once — replaces
   n Python iterations and 2n NumPy calls with one BLAS `sgemv`. That is
   commonly a 50-100x speedup at n in the thousands, with **zero** loss of
   accuracy and no index to maintain. It should be tried before any approximate
   index is considered.
2. **Normalizing at write time removes half the work.** `cosine_similarity`
   currently computes `‖b‖` for every stored vector on every lookup, even though
   `b` never changes. Store vectors pre-normalized and cosine similarity reduces
   to a plain dot product. See [embeddings.md](embeddings.md).

## Production design

### The `VectorIndex` interface

```python
class VectorIndex(Protocol):
    def add(self, entry_id: int, vector: np.ndarray) -> None: ...
    def remove(self, entry_id: int) -> None: ...
    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]: ...
    def build(self) -> None: ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...
    @property
    def count(self) -> int: ...
```

The index maps opaque integer IDs to vectors and returns scored IDs. It never
holds responses — those live in the `StorageBackend`
([storage.md](storage.md)). Keeping it ID-only means the index can be rebuilt
from storage at any time, and can live in a different process or on a different
machine than the payloads.

`search` returns the top *k*, not a single best match, even though the current
cache only wants one. Two reasons: the threshold filter should be applied after
retrieval (an approximate index may return the true best match in position 2),
and reranking (see product quantization below) needs candidates.

### HNSW — the default upgrade path

Hierarchical Navigable Small World graphs, via **hnswlib** (small, focused,
excellent Python bindings) or **faiss** (`IndexHNSWFlat`, if you want its other
index types too).

```python
index = hnswlib.Index(space="cosine", dim=384)
index.init_index(max_elements=1_000_000, M=16, ef_construction=200)
index.set_ef(50)          # query-time recall/latency dial
index.add_items(vectors, ids)
```

The three parameters that matter:

- **`M`** — edges per node in the graph. Memory is roughly
  `n * (4*dim + 8*M)` bytes. Higher `M` improves recall on hard, high-dimensional
  data and costs memory. 16 is a sane default; 32-64 for high-recall needs.
- **`ef_construction`** — how hard the builder searches when inserting. Higher
  means a better graph and slower builds. 200 is a reasonable default.
- **`ef` (query time)** — how many candidates to explore per search. This is the
  live recall/latency dial and can be tuned *without rebuilding*. It should be
  exposed as runtime config.

Search is roughly O(log n). At a million vectors, a query is typically well
under a millisecond, against tens of milliseconds for an exact scan.

**The critical framing for a cache: approximate recall loss is not a
correctness bug.** If HNSW at `ef=50` returns the true nearest neighbour 98% of
the time, then 2% of what would have been hits become misses. A miss is safe —
you call the LLM and get a correct answer, slightly slower and slightly more
expensively. Compare this to a search engine, where a missed result is a visibly
wrong page. This asymmetry means a semantic cache can run at far lower recall
settings than most ANN applications, and should trade recall for latency and
memory more aggressively than the defaults assume. The failure mode that
actually matters is a *false positive* — serving a wrong cached answer — and
that is governed by the similarity threshold ([lifecycle.md](lifecycle.md)), not
by the index.

**HNSW's real weakness here is deletion, and it collides directly with LRU.**
hnswlib supports `mark_deleted()`, which tombstones a node: it stays in the
graph, still gets traversed, still consumes memory, and is merely filtered from
results. There is no true removal, and repeated churn degrades graph quality
because deleted nodes remain as structural links. A cache with LRU eviction
deletes constantly — potentially on every write once at capacity. The
mitigations:

- **Periodic rebuild.** Rebuild the index from live entries when the tombstone
  ratio crosses a threshold (say 20%). Build a new index off to the side, then
  atomically swap the reference. Costs a transient doubling of index memory.
- **Reuse IDs.** hnswlib allows re-adding a deleted label, reclaiming the slot
  rather than growing.
- **Segment the index.** Multiple smaller indexes searched together, with
  rebuilds happening one segment at a time (this is essentially the Lucene
  segment-merge model). Bounds rebuild cost and memory spikes.
- **Reduce eviction pressure.** With larger capacity and TTL-driven expiry
  instead of aggressive LRU, deletion becomes rare enough to be a background
  concern.

This is the single most important thing to know before adopting HNSW here, and
it is not obvious from any "add a vector index" tutorial.

### IVF — for very large datasets

`faiss.IndexIVFFlat`: partition the vector space into `nlist` Voronoi cells by
k-means, and at query time search only the `nprobe` nearest cells.

```python
quantizer = faiss.IndexFlatIP(384)
index = faiss.IndexIVFFlat(quantizer, 384, nlist=4096, faiss.METRIC_INNER_PRODUCT)
index.train(training_sample)   # required; ~30-256 vectors per centroid
index.add(vectors)
index.nprobe = 16              # recall/latency dial
```

Where it wins over HNSW: **memory**. IVF stores the vectors plus a small
centroid table and an inverted list structure — close to raw vector size. HNSW
adds a graph with `M` edges per node on top, which at `M=32` is a substantial
fraction of the vector data itself. At tens or hundreds of millions of entries,
that difference decides whether the index fits in RAM.

Where it loses: recall per unit of latency is generally worse than HNSW at small
and medium scale, and it requires **training**. `index.train()` needs a
representative sample; a rule of thumb is 30-256 vectors per centroid, so
`nlist=4096` wants roughly 100k-1M training vectors. Worse, the clustering
reflects the *query distribution at training time*. A cache's prompt
distribution drifts — new products, new docs, seasonal topics — and stale
centroids degrade recall silently. Periodic retraining plus reindexing becomes
an operational chore that HNSW does not have.

### Product quantization — for memory-constrained deployments

`faiss.IndexIVFPQ` compresses each vector into `m` sub-vectors, each quantized
to a codebook of `2^nbits` centroids.

For 384 dimensions with `m=48, nbits=8`: each vector becomes 48 bytes instead of
1536, a **32x compression**. A billion vectors goes from 1.5 TB to 48 GB.

The cost is accuracy — distances are computed against reconstructed
approximations. The standard remedy is a **two-stage search**: retrieve a
generous candidate set (say top 100) from the compressed index, then rerank
those candidates against their exact vectors and keep the best. This restores
most of the lost accuracy for a small extra cost, but it requires the exact
vectors to be retrievable from somewhere — Postgres or S3
([storage.md](storage.md)) — which reintroduces I/O on the hot path.

Two refinements worth naming: **OPQ** (`faiss.IndexPreTransform` with
`OPQMatrix`) applies a learned rotation before quantizing and reliably improves
PQ accuracy for very little cost; and **`nbits=8`** should essentially always be
the choice, since it keeps codes byte-aligned and SIMD-friendly.

For this project's realistic scale, PQ is almost certainly unnecessary. It is
documented here because it is the answer when someone asks "what if we cached
every prompt from a year of production traffic," and because the reranking
pattern is worth knowing.

### Brute force stays correct below the crossover

**This is the most important section in this file.** The default assumption that
a vector index is an upgrade is wrong at small scale, and the arithmetic is easy
to do.

An exact scan of `n` vectors of dimension `d` in float32 is a matrix-vector
product: `n * d` multiply-adds, and `n * d * 4` bytes read from memory. On a
modern core, this is **memory-bandwidth bound**, not compute bound — roughly
20 GB/s of usable single-threaded bandwidth:

| Entries | Vector data | Exact scan (single core) |
| --- | --- | --- |
| 1,000 | 1.5 MB | ~0.08 ms |
| 10,000 | 15 MB | ~0.8 ms |
| 100,000 | 154 MB | ~8 ms |
| 1,000,000 | 1.5 GB | ~80 ms |

Now compare against the cost the cache *already* pays on every semantic lookup:
embedding the query with `all-MiniLM-L6-v2` on CPU takes roughly **5-15 ms**.
That is the yardstick. The scan is not worth optimizing while it is small
relative to the embedding call that must happen anyway.

- **Below ~10k entries**, the scan is under a millisecond — under 10% of the
  embedding cost. An index would be optimizing something invisible while adding
  build time, memory, tombstone management, and recall loss. Brute force is
  simply correct here.
- **Around 50k-100k entries**, the scan becomes comparable to the embedding
  call and starts to dominate p99. **This is the crossover.**
- **Above ~100k entries**, the scan dominates, and HNSW turns a ~10 ms scan into
  a ~0.2 ms search. The index clearly pays for itself.

So: **the crossover is roughly 50,000-100,000 entries** for 384-dimensional
vectors on CPU. Two caveats that shift it:

- Using an **API-based embedder** ([embeddings.md](embeddings.md)) adds 20-100 ms
  of network latency to every miss, pushing the crossover *far* higher — the
  scan is noise next to a network round trip until well past a million entries.
- Using a **GPU or ONNX-optimized local embedder** cuts embedding to ~1 ms and
  pulls the crossover *down* toward 10k.

The system should therefore ship `BruteForceIndex` as a real, supported
implementation of `VectorIndex` — not a placeholder — and default to it, with
the option to switch or auto-promote to HNSW past a configured entry count.
Auto-promotion is attractive but should be explicit and logged; a cache that
silently changes its recall characteristics as it grows is hard to debug.

## Why it matters

- **The scan is the only part of the design that degrades superlinearly with
  success.** A cache that works attracts more entries; more entries make it
  slower; at some point the cache adds more latency than it saves and quietly
  becomes a liability. Everything else here scales gracefully.
- **The index determines the latency floor for a miss.** Every miss pays embed +
  search + upstream LLM call. Search is the only one of the three that grows
  with cache size.
- **Pluggability is what allows honesty.** With a `VectorIndex` interface you can
  run brute force and HNSW side by side on real traffic and *measure* recall
  loss instead of assuming it. That measurement is exactly what increment 6's
  benchmark script is for.

## Tradeoffs

| Decision | In favor | Against |
| --- | --- | --- |
| Vectorized brute force (matmul) | 50-100x faster than the current loop; exact; no new dependency, no index state | Still O(n); needs a contiguous matrix kept in sync with the store, including on eviction |
| HNSW | Best recall-per-latency; tunable at query time via `ef`; ~O(log n) | Deletion is only tombstoning, which collides badly with LRU; graph memory on top of vectors; rebuilds needed |
| IVF | Much lower memory at very large n; simple parameters | Requires training on a representative sample; centroids go stale as prompt distribution drifts; worse recall/latency than HNSW at moderate n |
| Product quantization | 32x memory reduction; enables billion-scale in RAM | Lossy; needs a rerank stage against exact vectors, which reintroduces I/O; extra training step |
| Keep brute force below the crossover | Exact, zero maintenance, trivially debuggable | Requires resisting the instinct that "real systems use a vector index" |
| Auto-promote brute force to HNSW at a threshold | No manual tuning as the cache grows | Recall characteristics change under the operator's feet; must be explicit and logged |

**When the current design is right:** any cache under roughly 50k entries with
a local CPU embedder, and effectively any size at all if the embedder is an API
call. Given `max_size` currently defaults to 1000, the present brute-force scan
is not merely acceptable — it is faster end to end than an HNSW index would be,
because it skips the index maintenance entirely.

---

**Related:** [storage.md](storage.md) (where vectors are persisted; pgvector and
Redis Stack embed their own indexes) · [embeddings.md](embeddings.md) (dimension
and normalization drive index cost) · [distributed.md](distributed.md) (IVF's
clustering idea, applied across machines) · [lifecycle.md](lifecycle.md) (the
threshold, which governs false positives — the index governs false negatives)
