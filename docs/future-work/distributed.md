# Distributed Operation

> Part of [Future Work](README.md). Design only — none of this is implemented.

## Current state

`app/main.py` creates one module-level `cache = Cache()` shared by every request
in the process. There is no coordination of any kind, and the architecture doc
already notes the consequence: cache state resets whenever the process restarts.

Two things follow that are worth stating plainly, because they are easy to miss:

- **`uvicorn --workers 4` today makes the cache worse, not better.** Each worker
  process gets its own `Cache` and its own copy of the embedding model. Four
  workers means four independent caches, each holding roughly a quarter of the
  useful entries, plus four times the model memory. A prompt cached by worker 1
  is a miss on worker 2. The aggregate hit rate is *lower* than a single-worker
  deployment with the same total memory.
- **There is no tenant concept at all.** Every prompt goes into the same
  keyspace. Two users asking similar questions can be served each other's cached
  responses. For a single-user learning project this is invisible; for anything
  multi-user it is a data leak, not a feature.

## Production design

### Sharding — and why semantic search resists it

Consistent hashing is the standard answer for distributing a cache: hash the key
onto a ring of points, walk clockwise to find the owning node, and use virtual
nodes (typically 100-200 per physical node) so that load stays balanced and
adding or removing a node only remaps `1/n` of the keyspace instead of
reshuffling everything. `uhashring` implements this in Python; Redis Cluster
does its own variant with 16384 fixed hash slots.

**And it does not work for the part of this system that matters.**

Consistent hashing routes an *exact key* to exactly one node. That is perfect
for the exact-match fast path in `Cache.lookup`. But the semantic path asks
"which stored vector is nearest to this query vector," and the nearest vector
can be on any node — hashing the prompt string scatters semantically similar
prompts uniformly across the ring, since a hash function is designed to destroy
exactly the locality that similarity search needs. A semantic cache does not
shard like a key-value cache. Three real options:

**1. Scatter-gather.** Broadcast the query to all shards, take the best result.
Correct and simple. Costs: query latency becomes the *slowest* shard's latency
(tail amplification — with 10 shards, a p99 event on any one of them becomes a
p90 event overall), and total work per query scales with shard count rather than
being divided by it. Acceptable up to a handful of shards; poor beyond that.

**2. Semantic sharding.** Cluster the embedding space with k-means and assign
each centroid to a node, so similar prompts land on the same shard. A query
computes its nearest centroid and visits only one or two nodes. This preserves
locality and keeps per-query work constant as the cluster grows. It is IVF
([indexing.md](indexing.md)) applied across machines, and it inherits IVF's
problems: it needs training on a representative sample, the centroids go stale
as the prompt distribution drifts, load balance depends on how evenly prompts
distribute across clusters (they will not — real query distributions are heavily
skewed), and rebalancing means moving data.

**3. Replicate the index, shard the payloads.** The asymmetry that makes this
work: an embedding is ~1.5 KB, while an LLM response can be several KB to tens
of KB. Give **every** node the full vector index and let each node store only
its share of the responses, sharded by consistent hashing. A lookup then does
its similarity search entirely locally, gets an entry ID, and fetches the
payload from whichever node owns it — one local search plus one point lookup.

At 10 million entries, the replicated index is ~15 GB of vectors on every node,
which is large but tractable, and the responses — the actually bulky part —
divide across the cluster. Better still, pair it with a shared
`StorageBackend` ([storage.md](storage.md)): the index lives in every node's
RAM, the payloads live in Redis or Postgres, and nodes become stateless and
trivially autoscalable. **For realistic cache sizes this is the recommended
design**, and it sidesteps the sharding problem rather than solving it.

### Replication

A cache has a property that makes replication dramatically easier than it is for
a database: **losing a replica's data costs a cache miss, not data loss.**
Nothing here needs a quorum, synchronous commits, or consensus on every write.

Leader-follower per shard is enough. One writer accepts mutations and streams
them asynchronously to followers, which serve reads. Followers lag by
milliseconds; a stale follower serves a slightly older cache, which means an
occasional avoidable miss and, at worst, briefly serving an entry that was just
invalidated — an argument for keeping TTLs comfortably longer than replication
lag ([lifecycle.md](lifecycle.md)).

**The strong recommendation is to not implement any of this.** Use the storage
backend's replication: Redis Sentinel or Redis Cluster, or Postgres streaming
replication managed by Patroni. If leader election is genuinely needed for
application-level coordination, use etcd or Consul as a lock service rather than
embedding a Raft implementation. Distributed consensus is a category of software
that is very easy to write and very hard to write correctly, and a cache does
not earn the risk.

Where replication *does* need application awareness: the vector index. If each
node builds its own HNSW index from the shared store, indexes drift — different
insertion orders produce different graphs and therefore slightly different
approximate results per node. Usually harmless, occasionally confusing when
debugging ("why did the same query hit on one pod and miss on another"). The
alternative is to build once and distribute the serialized index via S3
([storage.md](storage.md)), which guarantees identical results at the cost of a
build-and-publish pipeline.

### Multi-tenant namespaces

Every key becomes `(tenant_id, namespace, prompt_hash)`, and `tenant_id` comes
from the authenticated principal — **never from the request body**
([security.md](security.md)). Two isolation levels:

**Logical isolation** — one shared index, filtered by tenant. Memory-efficient
and handles many small tenants well. The problem is that filtered ANN search is
genuinely hard: *pre-filtering* (restrict to the tenant's IDs, then search) loses
the index's structure and degrades toward a scan, while *post-filtering* (search
globally, then drop other tenants' results) can return zero results for a small
tenant, because the global top-k may contain none of their entries. faiss offers
`IDSelector`, pgvector benefits from partial indexes per tenant, and hnswlib
supports a filter callback — all of them with recall or performance caveats at
high selectivity.

**Physical isolation** — one index and one keyspace per tenant. Clean, simple,
no filtering problem, and a tenant can be deleted by dropping their partition.
The cost is per-tenant overhead: with thousands of small tenants you get
thousands of tiny indexes, and per-index fixed costs dominate.

A practical hybrid: physical isolation for large tenants, a shared filtered
index for the long tail, with promotion when a tenant crosses a size threshold.

**Cross-tenant sharing must be default-deny.** There is a real temptation to
share entries — two tenants asking the same general question could share one
cached answer, improving hit rate. It is also how one tenant's proprietary
prompt and the response derived from it get served to another. If it is offered
at all, it should be opt-in, restricted to an explicitly designated "public"
namespace that tenants write to deliberately.

### Cache warming

A cold cache has a 0% hit rate. With shared storage ([storage.md](storage.md))
this mostly disappears, but it still matters for in-process index state, new
regions, and disaster recovery.

**Sources**, in rough order of value: the most recent snapshot from object
storage; historical query logs replayed through the embedder; and the top-K
entries by `hit_count` from the durable store — which is where the SQL
queryability of the Postgres backend pays off directly.

**The Pareto shape is what makes warming worth doing.** Real query
distributions are close to Zipfian: a small fraction of distinct prompts account
for a large fraction of traffic. Loading the top 1,000 entries by historical hit
count typically recovers most of the achievable hit rate immediately, at a tiny
fraction of the cost of loading everything. Warming should be top-K by
popularity, not a full restore.

**Strategies:**

- **Eager** — load everything before accepting traffic. Highest hit rate at t=0,
  but startup blocks for as long as the load takes, which interacts directly
  with Kubernetes probes ([deployment.md](deployment.md)) and slows every deploy.
- **Lazy background** — accept traffic immediately and warm in the background.
  No startup delay; a few minutes of degraded hit rate.
- **Gated hybrid (recommended)** — load the top-K synchronously, gate the
  readiness probe on that finishing, then continue warming in the background.
  Bounds startup time to a known quantity while capturing most of the benefit.

Warming should also be rate-limited and observable, since a fleet-wide restart
otherwise means every pod hammering the store simultaneously — a thundering herd
against the exact system you need to be healthy during a recovery.

## Why it matters

- **Horizontal scaling currently makes this system worse.** That is not a
  missing feature; it is a property that makes the standard response to load
  actively counterproductive. Shared state is what turns adding replicas from a
  hit-rate dilution into a throughput win.
- **Multi-tenancy is a correctness boundary, not a feature tier.** Without
  `tenant_id` in the key, similarity matching will eventually serve one
  customer's response to another. The failure is silent, plausible-looking, and
  exactly the kind that ends up in an incident report.
- **Sharding is where semantic caching genuinely differs from ordinary caching.**
  Most distributed-cache intuition transfers directly to this project — except
  the one part that defines it. Recognizing that early avoids building a hash
  ring that turns out to solve the wrong half of the problem.

## Tradeoffs

| Decision | In favor | Against |
| --- | --- | --- |
| Consistent hashing on the prompt key | Standard, balanced, minimal remap on membership change | Only helps the exact-match path; destroys the locality semantic search needs |
| Scatter-gather | Correct, simple, no clustering to maintain | Latency = slowest shard; total work grows with shard count; poor past a handful of nodes |
| Semantic sharding | Preserves locality; constant per-query work | Needs training and periodic re-clustering; skewed prompt distributions cause load imbalance; rebalancing moves data |
| Replicate index, shard payloads | Local search, no scatter-gather, exploits the 1.5 KB vs. tens-of-KB asymmetry | Index memory on every node; caps total entries at what one node's RAM holds |
| Async leader-follower replication | Cheap; a cache tolerates staleness because a stale replica just means a miss | Brief windows where invalidated entries are still served by a lagging follower |
| Use the backend's replication | Battle-tested; no consensus code to get wrong | Ties you to that backend's operational model and failover semantics |
| Logical tenant isolation | Memory-efficient; scales to many small tenants | Filtered ANN is hard: pre-filter degrades to a scan, post-filter can return nothing for small tenants |
| Physical tenant isolation | Clean isolation; trivial deletion; no filter problem | Per-tenant fixed overhead; poor fit for thousands of tiny tenants |
| Gated hybrid warming | Bounded startup, most of the hit rate immediately | Needs popularity tracking and a rate limiter to avoid a restart thundering herd |

**When the current design is right:** one process, one user, one machine. A
single shared `Cache` global with no coordination is not a compromise at that
scale — it is the correct design, and every mechanism here is overhead until
there is a second process that needs to see the same entries.

---

**Related:** [storage.md](storage.md) (shared state is what makes stateless
nodes possible) · [indexing.md](indexing.md) (IVF is semantic sharding on one
machine) · [security.md](security.md) (tenant isolation as a security boundary) ·
[deployment.md](deployment.md) (readiness probes and warming interact directly)
