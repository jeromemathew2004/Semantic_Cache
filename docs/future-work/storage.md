# Storage Backends

> Part of [Future Work](README.md). Design only — none of this is implemented.

## Current state

`Cache._store` in `app/cache.py` is a `collections.OrderedDict[str, CacheEntry]`
living in the process's heap. Each `CacheEntry` is a dataclass holding a
`response: str` and an `embedding: np.ndarray` (384 float32s, ~1.5 KB). The
`OrderedDict` does double duty as the LRU recency tracker via `move_to_end()`
and `popitem(last=False)`.

The consequences, all of them fine for v1 and none of them fine in production:

- **Nothing survives a restart.** `app/main.py` constructs one module-level
  `cache = Cache()`; when the process dies, every entry dies with it and the
  next deploy starts at a 0% hit rate.
- **Nothing is shared.** Two uvicorn workers are two independent caches.
- **Capacity is bounded by one machine's RAM**, and by an entry *count*
  (`max_size`, default 1000) rather than actual memory — a deliberate v1
  simplification recorded in `../decisions.md`.

Increment 5 on the build plan adds a JSON snapshot on shutdown/reload. That is
the right next step and it is *not* what this document describes; this is the
layer after that one.

## Production design

### The `StorageBackend` interface

The central move is to stop letting `Cache` own a dict and instead have it own
an interface, the same way it already owns an `Embedder` protocol rather than
calling `sentence-transformers` directly (see `../decisions.md`). That existing
decision is the template.

```python
class StorageBackend(Protocol):
    async def get(self, namespace: str, key: str) -> CacheEntry | None: ...
    async def put(self, namespace: str, key: str, entry: CacheEntry) -> None: ...
    async def delete(self, namespace: str, key: str) -> bool: ...
    async def touch(self, namespace: str, key: str) -> None: ...
    async def evict_lru(self, namespace: str, count: int) -> list[str]: ...
    async def scan(self, namespace: str) -> AsyncIterator[tuple[str, CacheEntry]]: ...
    async def size(self, namespace: str) -> int: ...
    async def health(self) -> HealthStatus: ...
```

Three design points worth being explicit about:

**`touch()` is separate from `get()`.** The current code calls `move_to_end()`
on both exact and semantic hits — including on a *different* key than the one
queried, when a paraphrase matches (see `../decisions.md`, "Semantic hits
refresh LRU recency"). A backend interface has to expose that as its own
operation, because the key being refreshed is not always the key being fetched.

**Storage is separate from the vector index.** `StorageBackend` owns durability
and metadata; the `VectorIndex` in [indexing.md](indexing.md) owns "which
entries are near this vector." Some backends (pgvector, Redis Stack) implement
both, and the composition layer should be able to notice that and skip
maintaining a second index — but the interfaces stay distinct so a
Postgres-for-durability plus hnswlib-in-RAM combination is expressible.

**Everything takes a `namespace`.** Retrofitting multi-tenancy later means
touching every method. See [distributed.md](distributed.md).

Backend selection becomes config (`storage.backend: redis`), resolved by a
registry at startup — see [deployment.md](deployment.md).

### In-memory (`InMemoryBackend`)

Today's `OrderedDict`, moved behind the interface. It stays as the default for
tests and local development: no external process, no I/O, deterministic. The
test suite in `tests/test_cache.py` should keep running against this backend so
it stays fast, with a smaller conformance suite run against every backend.

### Redis (`RedisBackend`)

`redis-py` (which absorbed `aioredis`; use `redis.asyncio`), against Redis 7+
or Valkey. This is the pragmatic middle ground: sub-millisecond, shared across
workers and replicas, and it already solves several problems by hand.

- **Layout:** a hash per entry, `semcache:{ns}:entry:{key}`, with fields
  `response`, `embedding` (raw `np.ndarray.tobytes()`, not JSON — a 384-dim
  float32 vector is 1536 bytes raw versus roughly 5-8 KB as a JSON float
  array), `model`, `embedding_space`, `created_at`, `hit_count`.
- **TTL is free**: `EXPIRE` / `SETEX` per key, which hands you most of
  [lifecycle.md](lifecycle.md)'s TTL section.
- **Eviction is free, but subtly wrong for this use case.** Setting
  `maxmemory-policy allkeys-lru` lets Redis do the eviction, and it is
  memory-based rather than count-based, which fixes the limitation recorded in
  `../decisions.md`. The catch: Redis refreshes recency on *its* accesses. A
  semantic hit that matches a paraphrase never touches the matched key through
  Redis unless you explicitly `TOUCH` it, so the behavior this project
  deliberately built in increment 3 would silently regress. The backend must
  issue an explicit `TOUCH` on semantic hits. This is a good example of a
  managed feature that looks like a free win and quietly changes semantics.
- **Vector search, optionally**: Redis Stack / RediSearch supports
  `FT.CREATE ... SCHEMA embedding VECTOR HNSW 6 TYPE FLOAT32 DIM 384
  DISTANCE_METRIC COSINE`, making Redis both the store and the index. Worth it
  if you already run Redis Stack; not worth adopting Redis Stack solely for
  this, since hnswlib in-process is faster.
- **Durability**: RDB snapshots plus AOF (`appendfsync everysec`). Redis's own
  persistence design is exactly the snapshot/WAL hybrid discussed below, and
  using it is strictly less work than reimplementing it.
- **Scaling**: Redis Cluster shards by CRC16 over the key into 16384 slots.
  Note that this shards by *exact key*, which does not help semantic lookup at
  all — see [distributed.md](distributed.md).

### Postgres + pgvector (`PostgresBackend`)

`asyncpg` or SQLAlchemy 2.0 async, with the `pgvector` extension and the
`pgvector-python` adapter. This is the choice when durability and queryability
matter more than raw latency.

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE cache_entries (
    id              bigserial PRIMARY KEY,
    namespace       text        NOT NULL,
    prompt_hash     bytea       NOT NULL,
    prompt          text        NOT NULL,
    response        text        NOT NULL,
    embedding       vector(384) NOT NULL,
    embedding_space text        NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    last_used_at    timestamptz NOT NULL DEFAULT now(),
    hit_count       bigint      NOT NULL DEFAULT 0,
    expires_at      timestamptz,
    UNIQUE (namespace, embedding_space, prompt_hash)
);

CREATE INDEX ON cache_entries
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX ON cache_entries (namespace, last_used_at);
```

- Cosine distance is the `<=>` operator, so similarity is `1 - (a <=> b)`.
  (`<->` is L2, `<#>` is negative inner product.) If vectors are L2-normalized
  at write time — see [embeddings.md](embeddings.md) — inner product is cheaper
  and equivalent.
- **LRU becomes a query**, not a data structure: `ORDER BY last_used_at LIMIT n`
  against the partial index. Recency updates become writes, which is the real
  cost — every hit is now an `UPDATE`, generating WAL and dead tuples for
  autovacuum to clean up. The fix is to batch recency updates in memory and
  flush them every few seconds, accepting slightly stale LRU ordering. For a
  cache, that is a free trade.
- **The genuine payoff is SQL.** "Hit rate by tenant last week", "the 50
  prompts responsible for 40% of hits" (which feeds cache warming in
  [distributed.md](distributed.md)), "entries whose responses cite a document
  we just changed" — all of these are queries, not new features. With Redis
  they are exports into something else.
- Declarative partitioning by `namespace` keeps per-tenant indexes small and
  makes dropping a tenant a `DROP PARTITION`.

### Object storage (`S3SnapshotStore`)

`boto3` or `aioboto3` against S3, or MinIO / Ceph RGW for self-hosted
deployments. This is explicitly **not** a hot-path backend — every operation is
tens of milliseconds, which is slower than simply calling the LLM. It serves
three jobs:

- **Cold snapshots and backup.** Periodic full dumps for disaster recovery, and
  for seeding a new region or environment from production traffic.
- **Cache warming.** A new node pulls the latest snapshot instead of starting
  cold — see [distributed.md](distributed.md).
- **The archive tier.** Entries evicted by LRU are not necessarily worthless.
  Writing them to S3 on eviction means a rebuild can restore months of history
  rather than only what fit in RAM.

Format matters more than it seems: use Parquet (via `pyarrow`) for the metadata
columns and either a `.npy` block or a fixed-width binary column for the
vectors. Parquet gives columnar compression and lets you read just the prompts
without pulling gigabytes of embeddings, and it is directly queryable by DuckDB,
Athena, or Spark for the offline analysis that [lifecycle.md](lifecycle.md)'s
threshold tuning needs. A newline-delimited JSON dump is simpler and roughly 5x
larger, which stops being acceptable somewhere around a million entries.

### Crash consistency: WAL versus periodic snapshots

Increment 5 plans a snapshot on shutdown. That covers a *graceful* shutdown and
nothing else — `SIGKILL`, an OOM kill, or a node failure loses everything since
the last write.

**Periodic snapshots** serialize the whole store every N seconds or writes.
Simple, one file, trivially restorable. Two costs: the pause (serializing
hundreds of thousands of entries is not instant, though a `fork()`-and-dump like
Redis's RDB moves the cost to copy-on-write page faults), and a data-loss window
equal to the snapshot interval.

**Write-ahead logging** appends every mutation to a log file *before* applying
it in memory, and replays it on startup. The knobs:

- **fsync policy.** `always` means every write is durable and every write pays a
  disk sync (~0.1-1 ms on NVMe, much worse on network storage). `everysec`
  bounds loss to one second at a fraction of the cost. `no` leaves it to the OS.
  Redis's `appendfsync` is the canonical version of this dial, and `everysec` is
  the right default for a cache specifically because the data is regenerable —
  the worst case is a handful of extra LLM calls, not lost user data.
- **Compaction.** A log grows without bound and replay time grows with it. You
  periodically rewrite it to contain only the operations needed to reconstruct
  current state (Redis calls this AOF rewrite; Postgres calls the equivalent
  boundary a checkpoint).
- **Record format.** Length-prefixed frames with a CRC32C per record, so a torn
  write at the tail is detectable and the log can be truncated to the last valid
  record rather than being declared corrupt.

**The right answer is both**, which is what mature systems converge on: periodic
snapshots to bound replay time, plus a WAL covering the window since the last
snapshot. Startup restores the snapshot and replays the log tail.

The honest caveat: if the backend is Redis or Postgres, **you should not build
any of this.** Both already implement it, correctly, with years of edge cases
handled. A hand-rolled WAL belongs only in the in-process backend, and even
there it is arguably a learning exercise rather than a necessity.

## Why it matters

- **Cold starts are the dominant failure mode of a naive cache.** Every deploy,
  restart, autoscale event, and pod reschedule drops the hit rate to zero and
  sends full traffic to the LLM. A service that deploys twice a day with a
  20-minute warm-up spends a meaningful fraction of its life providing no
  benefit while still adding latency to every request.
- **Multiple workers multiply the damage.** `uvicorn --workers 4` today yields
  four caches, each holding a quarter of the useful entries, each paying full
  memory for its own copy of the model, and a hit rate well below what one
  shared cache of the same total size would deliver. Shared storage is what
  makes horizontal scaling *help* instead of dilute.
- **The interface is the actual deliverable.** Not "we use Redis," but "the
  choice of Redis is one line of YAML." That is what lets a team with a
  Postgres-only ops policy adopt this at all.

## Tradeoffs

| Decision | In favor | Against |
| --- | --- | --- |
| Interface over direct dict access | Backends become config; testable in isolation | Indirection for something with exactly one implementation today — genuinely premature for v1 |
| Async interface | Network backends need it; FastAPI is already async | Forces `Cache.lookup` to become async, infecting the call chain and the current synchronous tests |
| Redis | Fast, shared, TTL and eviction built in, ubiquitous in ops | Another process to run; memory-priced; its LRU silently ignores semantic hits without an explicit `TOUCH` |
| Postgres + pgvector | One system for vectors *and* metadata; durable; SQL analytics for free | 1-10 ms floor vs. Redis's sub-ms; recency updates cause write amplification; index build is expensive at scale |
| S3 snapshots | Cheap, durable, enables warming and offline analysis | Useless for hot reads; eventual consistency; another credential and failure mode |
| WAL over snapshots | Bounded data loss; no long pauses | Real complexity (fsync policy, compaction, torn writes) that Redis and Postgres already solved — build it only for the in-process backend |
| Memory-based capacity | Reflects the actual OOM risk | Requires estimating per-entry cost; less predictable in tests than the current count-based `max_size` |

**When the current design is right:** single process, single machine,
regenerable data, and a workload where losing the cache on restart costs a few
minutes of elevated LLM spend. That describes most projects before they have
real traffic, which is exactly why v1 is a dict.

---

**Related:** [indexing.md](indexing.md) (the search layer this pairs with) ·
[embeddings.md](embeddings.md) (what determines the vector column's dimension) ·
[distributed.md](distributed.md) (sharding these backends) ·
[lifecycle.md](lifecycle.md) (TTL, which Redis provides natively)
