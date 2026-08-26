# Embedding Providers

> Part of [Future Work](README.md). Design only — none of this is implemented.

## Current state

`app/embeddings.py` is already the closest thing in this project to a
production shape. It defines an `Embedder` protocol with a single method,
`embed(text) -> np.ndarray`; a `SentenceTransformerEmbedder` wrapping
`all-MiniLM-L6-v2` (384 dimensions); and `get_default_embedder()`, a lazy
module-level singleton so the model loads once per process. `Cache` depends on
the protocol, not the implementation — recorded in `../decisions.md` as a
deliberate choice specifically to make this swap cheap later.

What is missing is everything around the edges:

- **One embedder per process, chosen at construction.** No routing, no fallback,
  no per-tenant or per-model selection.
- **No identity on the vectors.** A `CacheEntry` stores an `embedding` with no
  record of which model produced it. Nothing prevents comparing vectors from
  two different models, and the result of doing so is meaningless numbers that
  look perfectly valid.
- **`embed()` is single-text and synchronous.** No batching, so writing 10,000
  entries means 10,000 separate forward passes.
- **Vectors are not normalized at write time**, so `cosine_similarity` in
  `app/embeddings.py` recomputes `‖b‖` for every stored vector on every lookup.

## Production design

### Provider abstraction

The protocol grows slightly, and gains an identity:

```python
class EmbeddingProvider(Protocol):
    @property
    def space(self) -> EmbeddingSpace: ...
    async def embed(self, text: str, kind: Literal["query", "document"]) -> np.ndarray: ...
    async def embed_batch(self, texts: list[str], kind: ...) -> np.ndarray: ...
```

```python
@dataclass(frozen=True)
class EmbeddingSpace:
    provider: str        # "sentence-transformers" | "openai" | "cohere" | "voyage"
    model: str           # "all-MiniLM-L6-v2"
    dimension: int       # 384
    normalized: bool     # unit-length at write time?
    revision: str        # model weights revision / API model version
    def id(self) -> str: # stable short hash, stored on every entry
        ...
```

Three additions over the current protocol, each earning its place:

**`kind`.** Several modern embedding models are *asymmetric* and require a
prefix that differs between the stored text and the query. E5 wants
`"query: "` and `"passage: "`; BGE wants an instruction prefix on queries only;
Cohere's API takes an explicit `input_type` of `search_query` or
`search_document`. Omitting these silently costs several points of retrieval
quality, and nothing in the output looks wrong. For a semantic *cache* there is
a genuine design question — the stored text and the query text are both user
prompts, so symmetric encoding (`kind="query"` for both) is often the better
choice — but the abstraction must be able to express it either way.

**`embed_batch`.** Batching is the difference between a usable and unusable
backfill. A local model encoding 64 texts at once is many times faster per text
than 64 separate calls, and every embedding API bills and rate-limits per
request. This is what makes migration ([below](#migrating-between-embedding-models))
and cache warming ([distributed.md](distributed.md)) practical.

**`space`.** Discussed at length below; it is the most important field in this
document.

### Local providers

`sentence-transformers`, as today, but with the production knobs turned:

- **ONNX Runtime via `optimum`.** Exporting the model to ONNX and running it
  through `onnxruntime` typically gives a 2-4x CPU speedup over PyTorch, and
  dynamic int8 quantization adds more on top with minimal quality loss for
  embedding models. On a CPU-only deployment this is the single highest-leverage
  optimization available, and it also drops `torch` from the runtime image
  ([deployment.md](deployment.md)).
- **Thread control.** PyTorch defaults to one thread per core. With multiple
  uvicorn workers each spawning a full thread pool, the workers fight for cores
  and throughput collapses. Set `OMP_NUM_THREADS` and `torch.set_num_threads()`
  explicitly.
- **Model choice.** `all-MiniLM-L6-v2` (384d) is fast and adequate.
  `bge-small-en-v1.5` (384d) is a near drop-in with better benchmark scores;
  `bge-base-en-v1.5` or `gte-base` (768d) trade 2x vector size and slower
  inference for better quality; `multilingual-e5-base` if prompts are not
  English-only. Vector size directly drives index memory
  ([indexing.md](indexing.md)) and the pgvector column type
  ([storage.md](storage.md)).

The defining property of local models: **no network dependency at request
time, no per-call cost, and prompts never leave the deployment.** That last one
is often the deciding factor — see [security.md](security.md).

### API providers

- **OpenAI** — `text-embedding-3-small` (1536d) and `-3-large` (3072d). Both are
  Matryoshka-trained, so the `dimensions` parameter truncates the vector at
  request time with graceful quality degradation. Requesting 512 dimensions from
  `-3-small` is a real option that cuts index memory 3x for a modest quality
  loss, and it is unusual among embedding APIs.
- **Cohere** — `embed-english-v3.0` / `embed-multilingual-v3.0` (1024d), with the
  mandatory `input_type` discussed above, and native int8/binary embedding
  output for memory-constrained storage.
- **Voyage** — `voyage-3` and domain-specific variants (`voyage-code-3`,
  `voyage-law-2`). Often the quality leader on retrieval benchmarks; worth
  considering when the cached prompts are domain-specific.

Operational requirements that come with any of them: retry with jittered
exponential backoff (`tenacity`), a circuit breaker so a provider outage
degrades to misses rather than hanging every request, a request timeout well
below the upstream LLM timeout, connection pooling via a shared `httpx.AsyncClient`,
and token-based cost accounting ([observability.md](observability.md)).

**The latency trap deserves its own paragraph.** A cache must be dramatically
faster than the thing it caches, or it is pure overhead. An API embedding call
costs 20-100 ms. If the upstream LLM responds in 2 seconds, a 50 ms embedding
call is a fine trade — hits return in ~55 ms, a 97% reduction. But it also means
**every miss now costs two network round trips instead of one**, so at a 30% hit
rate the cache adds 35 ms to 70% of requests to save 1.95 s on 30% of them. That
still nets out positive, but the calculation must actually be done, and it turns
sharply negative if the upstream is a fast local model. A local embedder at 5-15
ms has far more headroom. This is the main argument for defaulting to local
embedding even when an API would give better matching quality.

A **hybrid** is often best: local embeddings on the hot path for speed, with an
API provider used offline to re-embed and validate quality
([lifecycle.md](lifecycle.md)'s shadow mode is the natural vehicle).

### Normalization

If every vector is L2-normalized at write time, cosine similarity becomes a
plain dot product. This removes both norm computations from the inner loop of
`cosine_similarity`, lets pgvector and faiss use their faster inner-product
paths, and makes similarity scores directly comparable across the system. Most
sentence-transformers models can do it in the encoder
(`encode(..., normalize_embeddings=True)`). The only cost is that `normalized`
must become part of the `EmbeddingSpace` identity, because normalized and
unnormalized vectors from the same model are not interchangeable in an
inner-product index.

### Embedding spaces: the invariant that must not be broken

**Vectors from different models are not comparable.** Not "less accurate" —
meaningless. Cosine similarity between an `all-MiniLM-L6-v2` vector and a
`bge-small-en-v1.5` vector produces a number in `[-1, 1]` that looks entirely
plausible and encodes nothing. Both happen to be 384-dimensional, so nothing
crashes, no dimension check fires, and no test fails. The cache simply starts
returning wrong answers with confident similarity scores.

This is the most dangerous failure mode in the whole system, because it is
silent. The defense is to make the invariant structural:

- Every `CacheEntry` stores its `embedding_space` ID.
- Every index is scoped to exactly one space ([indexing.md](indexing.md)).
- Every lookup is scoped to the space of the embedder that produced the query
  vector. Entries in other spaces are not filtered out at scoring time — they are
  never candidates in the first place.
- Loading an index whose space ID does not match the configured embedder is a
  **fatal startup error**, not a warning. This is the check that catches a
  config change nobody thought about.

The `UNIQUE (namespace, embedding_space, prompt_hash)` constraint in
[storage.md](storage.md)'s schema encodes the same invariant at the database
level.

### Migrating between embedding models

Because spaces are isolated, upgrading a model means every existing entry is
invisible to the new space. The hit rate drops to zero for anything not
re-embedded. There are two honest strategies.

**Strategy A — let it age out (recommended default).** Deploy the new space,
write all new entries to it, keep serving reads from both (query the new space
first, fall back to the old), and let the old space expire via TTL or LRU. No
backfill, no batch job, no extra cost. The hit rate dips and recovers over
roughly one cache-lifetime.

This works because of a property specific to caches: **entries are
regenerable.** A cache miss is not data loss. Nearly every "how do we migrate
our embeddings" discussion assumes a search corpus that must be preserved; a
cache does not have that constraint, and the cheapest correct answer is usually
to not migrate at all.

**Strategy B — active backfill**, when the dip is unacceptable (a large,
expensive, high-hit-rate cache):

1. **Dual-write.** New entries are embedded into both spaces. The new space
   begins accumulating immediately; reads still go to the old space.
2. **Backfill.** A batch job scans stored entries and re-embeds their prompts
   into the new space via `embed_batch`. This is possible only because the
   prompt text is stored — currently it is, as the dict key. Rate-limit the job
   so it does not starve live traffic or exhaust an API quota.
3. **Shadow-compare.** Run both spaces in parallel and measure hit rate, score
   distribution, and — critically — hit *quality*
   ([lifecycle.md](lifecycle.md)). A model with better benchmark scores can
   still be worse for your prompt distribution, and the threshold almost
   certainly needs recalibrating, since `0.8` in one embedding space is not
   `0.8` in another. Score distributions differ per model; this is a common and
   costly oversight.
4. **Cut over** behind a flag, with the old space retained.
5. **Drain.** Delete the old space once the new one has been stable through a
   full traffic cycle.

Either way, a dimension change forces an index rebuild
([indexing.md](indexing.md)) and, for pgvector, a column type change and index
rebuild ([storage.md](storage.md)) — so the migration is not purely an
embeddings concern.

## Why it matters

- **The embedding model is the cache's definition of "the same question."** It
  determines every hit and every miss. Nothing else in the system can compensate
  for a model that maps distinct questions to nearly identical vectors.
- **The silent-corruption risk is uniquely bad here.** Almost every other
  misconfiguration in this system produces an error or an obvious miss. Mixing
  embedding spaces produces plausible-looking wrong answers, at scale, with no
  signal. Versioning is not bureaucracy; it is the only thing standing between a
  config change and a silent correctness failure.
- **Provider choice is a deployment constraint, not a preference.** Teams that
  cannot send prompts to a third party need local models; teams without GPUs and
  with strict latency budgets may need an API. A cache that hardcodes either is
  unusable for half its potential users.

## Tradeoffs

| Decision | In favor | Against |
| --- | --- | --- |
| Local sentence-transformers | No network, no per-call cost, no data egress, 5-15 ms | Heavy install (`torch`), model weights in the image, CPU-bound, quality below the best APIs |
| API providers | Best quality, no local compute, no model ops | 20-100 ms per call, per-token cost, rate limits, an outage dependency, prompts leave the deployment |
| ONNX / int8 quantization | 2-4x CPU speedup; drops `torch` from the runtime image | An export step in the build; tiny quality loss; another artifact to version |
| Normalize at write time | Removes both norms from the hot loop; enables inner-product indexes | Becomes part of space identity; a mixed corpus of normalized and raw vectors is silently wrong |
| Explicit `EmbeddingSpace` on every entry | Makes the "never compare across models" invariant structural | Extra column, extra index partition, and real complexity for a project that will realistically use one model |
| Age-out migration (A) | Zero cost, zero code, exploits the fact that cache data is regenerable | A hit-rate dip lasting one cache lifetime |
| Backfill migration (B) | No dip; lets you measure the new model before committing | A batch job, dual-write complexity, full re-embedding cost, and threshold recalibration |
| Multiple simultaneous spaces | Enables migration and A/B testing | Multiplies index memory and query cost; needs routing logic on every path |

**When the current design is right:** one model, one process, one space. The
existing `Embedder` protocol plus the lazy singleton already covers that
correctly, and adding space versioning before a second model exists would be
machinery guarding an invariant nothing can currently violate.

---

**Related:** [indexing.md](indexing.md) (dimension and normalization drive index
cost) · [storage.md](storage.md) (the `vector(384)` column and space-scoped
uniqueness) · [lifecycle.md](lifecycle.md) (thresholds must be recalibrated per
space; shadow mode validates migrations) · [security.md](security.md) (whether
prompts may leave the deployment at all)
