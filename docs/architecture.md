# Architecture

Living reference of every Python file in the project. Updated whenever a
file is added, removed, or meaningfully changed — see the rule in
`CLAUDE.md`.

This file describes what exists. For what a production-grade version of these
same components would look like — pluggable storage, real vector indexes,
distribution, auth, deployment — see `future-work/README.md`. Nothing there is
implemented, and it is deliberately kept out of this file so that "what the code
does" and "what the code could become" never get confused.

## `app/__init__.py`

Empty. Its only job is to make `app/` an importable package, so `app.cache`
and `app.main` can be imported as `app.cache` / `app.main` (which matters
for how `tests/` imports them, and how uvicorn is pointed at `app.main:app`).

## `app/similarity.py`

**Purpose:** how two vectors are compared, and nothing else.

- **`cosine_similarity(a, b)`** — the raw formula (`dot(a, b) / (‖a‖ × ‖b‖)`),
  implemented by hand with `numpy` rather than calling a library's distance
  function. Cosine rather than Euclidean distance because embedding models
  constrain vector *direction* but not *magnitude*: a longer sentence can
  produce a longer vector than a near-synonymous short one, and Euclidean
  distance would read that length difference as a difference in meaning.

**Why it is its own module.** It used to live in `app/embeddings.py`, which
imports `sentence_transformers` at module level — measured at ~11.3 s. That made
`import app.storage` cost 11.5 s, because the storage layer needed these three
lines of numpy and nothing else, and it made the storage conformance suite take
16 s to test a dictionary. After the split, `import app.storage` costs 220 ms and
that suite runs in 0.18 s, with `torch` never imported at all. It also points the
dependency the right way: storage depends on how similarity is *defined*, not on
which model produced the vectors.

**Connections:** imports `numpy` only. Imported by `app/storage.py` and
re-exported by `app/embeddings.py`, so `from app.embeddings import
cosine_similarity` still resolves.

## `app/embeddings.py`

**Purpose:** the only place that knows how to turn text into a vector.
(Comparing two vectors moved to `app/similarity.py`.) Kept separate from
`app/cache.py` so the cache's matching *logic* (exact-then-semantic, threshold,
bookkeeping) doesn't depend on which embedding model produced the vectors.

- **`EmbeddingProvider`** (a `typing.Protocol`) — the contract `Cache` actually
  depends on: anything with an `embed(text) -> np.ndarray` method and a
  `name` attribute. Using a `Protocol` instead of an abstract base class
  means a new embedder doesn't need to inherit from anything, just match
  the shape — structural typing, not nominal. `name` was added in
  increment 5 for persistence: a snapshot records which model produced its
  vectors so `Cache.load_snapshot` can refuse a file written by a different
  one. It isn't used for matching, only for identity.
- **`class SentenceTransformerEmbedder`** — the only implementation so
  far. Wraps a `sentence_transformers.SentenceTransformer` (model:
  `all-MiniLM-L6-v2`) and exposes it through `embed()`, setting `name` to
  the model name it was constructed with. The model is
  loaded once in `__init__`, not per call — model loading (reading
  weights off disk) is comparatively slow, but a single loaded model can
  `encode()` many texts cheaply.
- **`get_default_embedder()`** — a lazily-initialized module-level
  singleton. The model isn't loaded when `app.embeddings` is *imported*,
  only the first time an embedding is actually needed, and every caller
  that doesn't supply its own `EmbeddingProvider` shares that one loaded model
  instead of each paying the load cost separately (this matters for
  tests, which construct many `Cache()` instances in one process).
- **`cosine_similarity`** — re-exported from `app/similarity.py`, where it now
  lives. Kept importable from here so existing callers don't break.

**Non-obvious bit:** `get_default_embedder()` mutates a module-level
global (`_default_embedder`) the first time it's called. This is the
standard lazy-singleton pattern, but it does mean the *first* call to
`embed()` anywhere in a process pays the one-time model-load cost
(visible as the "Loading weights" progress bar), while every call after
that is fast.

**Connections:** imports `cosine_similarity` from `app/similarity.py` purely to
re-export it. Imported by `app/cache.py` (for `EmbeddingProvider` and
`get_default_embedder`). Nothing else in the project touches
`sentence_transformers` directly — if the embedding source ever changes, this is
the one file that needs a new class, and it is the only module whose import
carries the ~11 s `torch` cost.

## `app/storage.py`

**Purpose:** where entries live and how they are searched. Added in increment 9
(Phase 2) to stop `Cache` depending on a concrete container, so the same
matching logic can run over an in-process `OrderedDict` or a Postgres table with
a pgvector index.

- **`class CacheEntry`** (dataclass) — the stored payload: `response` plus the
  `embedding` computed from the prompt at write time. Moved here from
  `app/cache.py`, since it is the unit *storage* stores; `app/cache.py`
  re-exports it so existing imports keep working.
- **`class SearchHit`** (dataclass) — `key`, `entry`, `similarity`: the nearest
  stored entry to a query vector and how near it was. Returned **regardless of
  any threshold**, which is deliberate — `Cache` reports the best similarity
  even on a miss, so a backend that filtered internally would throw away the
  number needed to say how close the nearest entry was.
- **`StorageBackend`** (a `typing.Protocol`) — the contract: `get`, `put`,
  `touch`, `evict_oldest`, `search`, `items`, `restore`, `clear`, and the
  mapping dunders `__len__` / `__contains__` / `__getitem__`.
- **`class InMemoryBackend`** — the reference implementation, wrapping an
  `OrderedDict`. `search` is the brute-force cosine scan that used to live
  inline in `Cache._lookup`, moved here unchanged.

**Non-obvious bits:**
- **The protocol is synchronous**, which is a deliberate commitment rather than
  an oversight. `psycopg` and `redis-py` both ship capable sync clients, and
  FastAPI runs sync route handlers in a threadpool, so a blocking backend call
  doesn't stall the event loop. Async would change every caller and every test
  at once; see `docs/decisions.md`.
- **`touch()` is separate from `get()`** because the key whose recency is
  refreshed is not always the key that was looked up: a semantic hit refreshes
  the *matched* entry. Folding recency into `get` would quietly break the
  increment 3 behaviour.
- **`search()` is part of storage rather than a separate `VectorIndex`.** A
  backend that could only be iterated would force every comparison into Python,
  which is exactly what a pgvector backend exists to avoid. Adding it later
  would have been a breaking change to every implementation.
- **The mapping dunders are part of the contract, not incidental.** 19
  assertions in the existing test suite read `cache._store` as a mapping
  (`"a" not in cache._store`, `restored._store["a"].embedding`,
  `cache._store.clear()`), and increment 9's acceptance criterion was that no
  test file change. They are also cheap in any backend — `__contains__` is a
  `SELECT 1`. The caveat is `__len__`, which is O(1) in memory but a `COUNT` in
  SQL, and `Cache.put` calls it on every insert.
- **Eviction policy is not here.** The backend offers `evict_oldest()` as a
  mechanism; `Cache` decides when to call it.

**Connections:** imports `cosine_similarity` from `app/similarity.py`. Imported
by `app/cache.py`. Deliberately knows nothing about `Cache`, thresholds, or
statistics — the dependency runs one way.

## `app/postgres.py`

**Purpose:** the production-grade `StorageBackend` — entries in a Postgres table
with an HNSW index over the vectors. Added in increment 11. Optional: nothing
imports it unless a Postgres backend is actually constructed.

- **`class PostgresBackend`** — implements the full `StorageBackend` protocol
  against `psycopg` 3 (synchronous, per the increment 9 decision). Config
  resolves constructor argument -> `SEMCACHE_POSTGRES_DSN` -> error, matching the
  `SEMCACHE_LLM_*` precedence pattern. `dimension` (default 384) is a constructor
  parameter because pgvector fixes vector width in the column type.
- **`_ensure_schema()`** — idempotent `CREATE EXTENSION / SEQUENCE / TABLE /
  INDEX IF NOT EXISTS`, run on construction so a fresh database needs no
  migration step.
- **`_to_array(value)`** — normalises whatever pgvector returns into a float32
  ndarray. Current versions hand back a `pgvector.vector.Vector` (which has
  `.to_numpy()`); older ones returned a numpy array directly, and this handles
  both rather than pinning a version.

**Schema:**

```sql
CREATE TABLE cache_entries (
    key       text        PRIMARY KEY,
    response  text        NOT NULL,
    embedding vector(384) NOT NULL,
    recency   bigint      NOT NULL   -- fed by a dedicated sequence
);
CREATE INDEX ON cache_entries USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON cache_entries (recency);
```

**Non-obvious bits — each one a place where SQL would silently diverge from the
contract:**
- **Recency is a sequence, not a timestamp.** `now()` returns *transaction*
  start time, so writes in one transaction tie and LRU ordering becomes
  ambiguous. `bigserial` is no good either — it only advances on insert, while
  `touch()` must bump an existing row. See `docs/decisions.md`.
- **`search()` orders by `embedding <=> %s, recency`.** Distance alone leaves
  ties to the planner; the contract (pinned in increment 10) says ties go to the
  older entry.
- **`touch()` checks `cur.rowcount == 0`** and raises `KeyError`. An `UPDATE`
  matching no rows is legal SQL and would otherwise silently no-op, where the
  protocol requires an error.
- **HNSW is approximate.** At scale `search()` may not return the true nearest
  neighbour, a genuine behavioural difference from `InMemoryBackend`. Postgres
  falls back to a sequential scan on small tables — `EXPLAIN` on a three-row
  table shows `Seq Scan` — so the conformance tests get exact results and cannot
  detect this. The divergence only appears at a scale no test currently reaches.
- **It is a separate module from `app/storage.py` on purpose.** Putting
  `psycopg` in the module `app/cache.py` imports on every run would undo the
  `app/similarity.py` import-cost work. Verified: `import app.storage` is 182 ms
  and does not load `psycopg`.

**Verified against** pgvector 0.8.6 on PostgreSQL 16.15 (the
`pgvector/pgvector:pg16` container on port 5433, since local PostgreSQL 18.4
holds 5432). End to end through `Cache` with real 384-dimension embeddings, a
paraphrase scored 0.9567 — identical to `InMemoryBackend` on the same pair, so
pgvector's `<=>` and the numpy `cosine_similarity` agree exactly.

**Connections:** imports `CacheEntry` and `SearchHit` from `app/storage.py`,
plus `psycopg` and `pgvector`. Imported by `tests/test_storage.py` only, and
lazily — inside the fixture, so the import cost is paid only when a DSN is
configured.

## `app/cache.py`

**Purpose:** the cache itself — matching logic, LRU eviction, and
bookkeeping, kept separate from both the HTTP layer and the embedding
implementation.

### `class LookupResult` (dataclass)

`CacheEntry` — the `response` plus its `embedding`, computed once at `put()`
time and not recomputed per lookup — **moved to `app/storage.py` in increment
9**, since it's the unit the storage layer stores rather than something the
matching logic owns. `app/cache.py` re-exports it through `__all__`, so
`from app.cache import CacheEntry` still works.

`LookupResult` is what `lookup()` returns — `response`,
`hit`, `match_type` (`"exact"` / `"semantic"` / `None`), and
`similarity`. Bundling all four into one object (rather than `lookup()`
returning just the response, as increment 1's `get()` did) exists
because there's now real information about *how* something matched that
callers — including the HTTP layer — need to expose.

### `class LatencyStats` (dataclass)

How long lookups took, for one outcome bucket. Holds just two numbers — a
`count` and a `total_ms` — and exposes `mean_ms` as a property that divides them,
returning `None` rather than dividing by zero when nothing has been recorded
(the same "no data is not the same as zero" distinction `hit_rate` handles by
returning `0.0`, resolved differently here because a mean of `0.0` ms would read
as "instantaneous" rather than "unmeasured"). `record(elapsed_ms)` adds one
sample.

Storing a running sum rather than a list of samples is what keeps memory
constant no matter how many lookups happen, and it's also why only the mean is
available — percentiles can't be recovered from a sum and a count, which
matters because a mean hides a slow tail (99 lookups at 1 ms plus one at
500 ms averages to a reassuring 6 ms). See `docs/decisions.md` for why that
tradeoff was taken for now.

### `class Cache`

Holds a `StorageBackend` in `_store` (see `app/storage.py`) plus
`hits`/`misses`/`evictions` counters, a `latency` dict of `LatencyStats` keyed
by outcome, a `threshold`, a `max_size`, and an injected `_embedder` (an
`EmbeddingProvider`; see `app/embeddings.py`). As of increment 9 the store is an
interface rather than an `OrderedDict` — `Cache` no longer knows whether entries
live in this process or in a database. `InMemoryBackend` is the default and
still uses an `OrderedDict` internally, for the same reason as before: it
doubles as the LRU recency tracker, preserving insertion order and allowing
O(1) rearrangement.

`Cache` keeps the eviction *policy* (when to evict) while the backend provides
the *mechanism* (`touch`, `evict_oldest`, `__len__`), and it applies the
similarity threshold itself rather than delegating it — both deliberate, see
`docs/decisions.md`.

- **`__init__(embedder=None, threshold=SIMILARITY_THRESHOLD,
  max_size=DEFAULT_MAX_SIZE, backend=None)`** — if no embedder is passed,
  falls back to the shared `get_default_embedder()` singleton rather than
  constructing a new one, so creating many `Cache()` instances (as the
  test suite does) doesn't reload the model each time. If no `backend` is
  passed it constructs a fresh `InMemoryBackend`, so `Cache()` behaves
  exactly as it did before increment 9. `threshold`
  defaults to `SIMILARITY_THRESHOLD = 0.8` and `max_size` defaults to
  `DEFAULT_MAX_SIZE = 1000` — both explicit, documented placeholders
  (see `docs/decisions.md`), not tuned values, and both overridable per
  instance (tests use small `max_size` values like `1` or `2` to
  exercise eviction without writing hundreds of entries).
- **`put(prompt, response)`** — embeds the prompt via `self._embedder`
  and hands a `CacheEntry` to `self._store.put()`, which is
  overwrite-on-duplicate and marks the key most-recently-used in one step.
  Eviction is checked *only* when the key was new (`is_new_key`, captured
  before the insert): if the store is now over `max_size`,
  `self._store.evict_oldest()` removes the least-recently-used entry and
  `self.evictions` is incremented. The `is_new_key` check matters because an
  overwrite doesn't grow the store, so checking size there could evict
  something on a call that added nothing.
- **`lookup(prompt)`** — as of increment 4, a thin timing wrapper. It records
  `time.perf_counter()`, delegates to `_lookup()`, and files the elapsed
  milliseconds into `self.latency[result.match_type or "miss"]`. That expression
  is the whole bucketing rule: `match_type` is already `"exact"` or `"semantic"`
  on a hit and `None` on a miss, so the three buckets fall out of the result
  object with no extra branching. The timing lives out here rather than inside
  `_lookup()` because `_lookup()` has four separate `return` statements —
  recording at each one would be four chances to forget the fifth. `perf_counter`
  specifically (not `time()` or `monotonic()`) because it's monotonic *and* the
  highest-resolution clock available, which matters when the fast path completes
  in ~15 microseconds.
- **`_lookup(prompt)`** — the two-tier search. Same logic as before increment 9;
  the scan itself now lives in the backend:
  1. Exact-key check first (`self._store.get(prompt)`) — `O(1)`. On a
     hit, `self._store.touch(prompt)` marks it as just-used, and
     `similarity` is hardcoded to `1.0` rather than actually computed,
     since there's nothing to compute (the string matched a stored
     string). This also means an exact-match lookup never calls the
     embedder at all.
  2. **The emptiness check happens before embedding**, not after. An empty
     store has nothing to compare against, so embedding first would be pure
     waste — this ordering is why a first-ever lookup costs microseconds
     rather than ~18 ms, and it is easy to lose when refactoring.
  3. Otherwise embeds the query *once* and calls `self._store.search()`,
     which returns the nearest `SearchHit` (key, entry, similarity) or
     `None`. If the score is `>= self.threshold` it's a `"semantic"` hit —
     `self._store.touch(best.key)` marks the *matched entry* (not the query
     string, which isn't a key) as just-used. Otherwise it's a miss, and the
     best score found is still returned as `similarity`, so a caller can see
     *how close* the nearest entry was. A miss never touches recency, since
     nothing was actually used.

  The threshold comparison stays here rather than moving into `search()`
  precisely so that near-miss score stays available — see
  `docs/decisions.md`. Every branch updates `hits` or `misses` exactly once,
  same principle as increment 1's `get()` (bookkeeping lives in one place,
  can't be forgotten by a caller). Semantic hits refreshing recency (not just
  exact hits) is deliberate — see `docs/decisions.md` for why.
- **`size`** / **`hit_rate`** (properties) — unchanged from increment 1.
  `evictions` is a plain counter attribute (like `hits`/`misses`), not a
  property, since nothing derives it from other state.
- **`overall_latency`** (property) — every bucket's `count` and `total_ms`
  summed into a fresh `LatencyStats`. Derived on each access rather than
  maintained as a fourth counter, so it can't drift out of sync with the
  per-bucket numbers it summarizes. Worth knowing that it's also the least
  useful of the four figures: it averages across paths that differ by ~1,500x,
  so it describes no real code path. See `docs/decisions.md`.

- **`save_snapshot(path)`** / **`load_snapshot(path)`** (increment 5) — JSON
  persistence, defaulting to `DEFAULT_SNAPSHOT_PATH` (`cache_snapshot.json`,
  gitignored). Both return an entry count.
  - The file is `{version, embedding_model, embedding_dim, entries}`, where
    `entries` is a **list** in LRU order, oldest first — not an object keyed by
    prompt. Recency is the store's ordering, so it has to survive the round
    trip, and a list guarantees that rather than relying on CPython dicts
    happening to preserve insertion order (JSON object keys are unordered by
    spec). Embeddings are written as float lists via `.tolist()`.
  - `save_snapshot` writes to a `.tmp` sibling and then `os.replace()`s it into
    position — atomic on Windows and POSIX — so a process killed partway
    through leaves the previous snapshot intact instead of a truncated file
    that never parses again.
  - `load_snapshot` rejects a file that's missing, unparseable, a different
    `version`, or written by a different `embedding_model`, logging a warning
    and returning 0 in each case rather than raising. It builds the new store
    completely before assigning it, so a failure partway leaves existing
    entries untouched. Restored vectors are pinned to `dtype=np.float32`, and
    the store is trimmed to `max_size` if the snapshot was written under a
    larger capacity.
  - Counters (`hits`/`misses`/`evictions`/`latency`) are deliberately not
    persisted. See `docs/decisions.md` for all of the above.

**Non-obvious bits:**
- Latency is bucketed by *outcome* because the exact and semantic paths do
  genuinely different amounts of work — an exact hit never calls the embedder.
  Measured: 0.015 ms exact versus 23.5 ms semantic. A single blended average
  would move with traffic mix rather than with the code, which is why the
  buckets exist — a statistic that responds to the workload instead of the
  software isn't measuring the software.
- The measurement excludes HTTP overhead by design (it's inside `Cache`, not the
  route), so it's a lower bound on what a client experiences, not an end-to-end
  figure.
- The exact-dict fast path isn't required for *correctness* — the
  brute-force scan alone would still find an identical prompt, since its
  cosine similarity with itself is 1.0 (or numerically indistinguishable
  from it). It exists purely to skip paying for an embedding call and an
  `O(n)` scan on every repeated exact prompt.
- Eviction is entry-count-based, not memory-based — `max_size` limits
  how many prompt→response pairs are stored, not how many bytes they
  take up. See `docs/decisions.md`.
- The `max_size` trim in `load_snapshot` deliberately does *not* increment
  `evictions`. That counter measures eviction caused by live traffic; folding
  a load-time adjustment into it would make one number mean two things.
- Storing embeddings rather than recomputing them makes the snapshot large —
  a 384-dim vector as JSON floats is ~8.5 KB against 1.5 KB raw, so a full
  1000-entry cache is roughly 8.6 MB. That's the deliberate cost of not
  spending ~23 seconds re-embedding on every start.

**Connections:** imports `EmbeddingProvider` and `get_default_embedder` from
`app/embeddings.py`, and `CacheEntry`, `InMemoryBackend` and `StorageBackend`
from `app/storage.py`. As of increment 9 it no longer imports `OrderedDict` or
`cosine_similarity` — both moved down into the storage layer. Imported by
`app/main.py` (`from app.cache import Cache`) and directly by
`tests/test_cache.py` and `tests/test_persistence.py`.

## `app/llm.py`

**Purpose:** the only place that knows how to call a language model. Shaped
deliberately like `app/embeddings.py` — a `Protocol` for the contract, one
concrete implementation — so that the rest of the project depends on "something
that turns a prompt into text" rather than on Ollama.

- **`LLMProvider`** (a `typing.Protocol`) — `name: str` and
  `call(prompt) -> str`. Nothing in it is Ollama-specific: no host, no endpoint
  path, no `stream` flag, no model-pull semantics. That absence is the whole
  point — an `OpenAIProvider` or `AnthropicProvider` is a new class that sets
  `name` and implements `call`, with no change to the protocol or its callers.
  `name` exists so callers can report which model produced an answer (the demo
  prints it), mirroring `EmbeddingProvider.name`.
- **`class LLMError`** — raised for any failure to get a completion.
  Deliberately *not* named after Ollama: a caller handling "the LLM didn't
  answer" shouldn't have to catch a provider-specific exception, or change its
  `except` clause when the provider is swapped.
- **`class OllamaProvider`** — posts to `{host}/api/generate` with
  `{"model", "prompt", "stream": False}` and returns the `response` field.
  Configuration resolves **constructor argument → environment variable
  (`SEMCACHE_LLM_MODEL`, `SEMCACHE_LLM_HOST`) → module default**, which is what
  lets the same script run against a different model with no code change.
  Defaults are `llama3.2:1b` (fast, for iteration) and
  `http://localhost:11434`; the timeout defaults to 120 s because a 3B model on
  CPU genuinely takes tens of seconds and a stingy default would look like a
  bug. Connection, timeout and HTTP-status failures are each translated into an
  `LLMError` carrying an actionable message — a refused connection says "Is it
  running?", since that is overwhelmingly the most common failure.

**Non-obvious bits:**
- `"stream": False` is load-bearing. Ollama streams newline-delimited JSON by
  default, so without it the response body is fragments rather than one object.
  There's a test asserting the flag is actually sent.
- The `client` constructor parameter exists for tests: `tests/test_llm.py`
  injects an `httpx.MockTransport` so request-building and error translation are
  exercised on machines with no Ollama running.
- **There is no `get_default_provider()` singleton**, and that divergence from
  `app/embeddings.py` is deliberate. That module caches its embedder because
  loading model weights costs seconds; constructing a provider costs an
  `httpx.Client`. A cache here would freeze the resolved model name at first
  construction and silently ignore a later env-var change. See
  `docs/decisions.md`.
- `httpx` was already a dependency (FastAPI's `TestClient` uses it), so this
  increment added none.

**Connections:** imports only `httpx` and `os`. Used by
`examples/live_demo.py` and `tests/test_llm.py`. Notably **not** imported by
`app/cache.py` or `app/main.py` — the cache still knows nothing about where
responses come from, and the service has no generate-on-miss endpoint.

## `app/config.py`

**Purpose:** deployment configuration, and the factory that assembles a `Cache`
from it. Added in increment 12. Before this, `app/main.py` called `Cache()` with
no arguments, so increment 11's Postgres backend was unreachable without editing
source.

- **`class Settings`** (`pydantic_settings.BaseSettings`) — reads `SEMCACHE_*`
  environment variables, falling back to a `.env` file, with real environment
  variables winning. Covers threshold, capacity, embedding model, backend
  choice, snapshot path, Postgres DSN/table/dimension, and the LLM
  model/host/timeout. Field constraints (`ge=0.0, le=1.0` on threshold, `ge=1`
  on capacity) plus a `model_validator` that rejects `backend=postgres` with no
  DSN mean a bad configuration fails at **boot** with a readable message rather
  than as a confusing error on the first request.
- **`effective_snapshot_path`** (property) — the default JSON path for the
  memory backend, `None` for Postgres, with an explicit `SEMCACHE_SNAPSHOT_PATH`
  overriding either. Snapshotting a durable database is wasted work, and would
  silently cap the restorable cache at whatever fits in one file.
- **`build_backend(settings)`** — returns the configured `StorageBackend`.
- **`build_cache(settings)`** — the single place that decides which backend,
  embedder, threshold and capacity a running service uses.
- **`describe(settings)`** — one-line startup summary, with the DSN password
  redacted.

**Non-obvious bits:**
- **The existing env var names still work, by construction.**
  `SEMCACHE_LLM_MODEL`, `SEMCACHE_LLM_HOST` and `SEMCACHE_POSTGRES_DSN` were
  already read directly by `OllamaProvider` and `PostgresBackend` in increments
  7 and 11. The `SEMCACHE_` prefix plus the field names `llm_model` /
  `llm_host` / `postgres_dsn` reproduces them exactly, so adopting `Settings`
  required no migration. There is a test asserting this.
- **There is deliberately no `lru_cache`d `get_settings()`.** That common
  FastAPI pattern freezes the environment at first call — the same footgun
  avoided in `app/llm.py`, and the one that would break the `SEMCACHE_LLM_MODEL`
  switch the demo relies on.
- **`PostgresBackend` is imported inside the `postgres` branch**, and the two
  Postgres defaults are *mirrored* here rather than imported, because
  `from app.postgres import DEFAULT_TABLE` pulls in `psycopg` just as surely as
  importing the class would. The rule: required dependencies
  (`sentence_transformers`) are imported eagerly, optional ones (`psycopg`) are
  not. `tests/test_config.py` asserts `psycopg` stays out of `sys.modules` when
  a memory backend is built, and that the mirrored constants have not drifted.
- **`python -m app.config`** prints the resolved configuration, which is the
  quickest way to see what a given environment actually produces.

**Connections:** imports constants from `app/cache.py`, `app/embeddings.py` and
`app/llm.py`; imports `app/storage.py` and `app/postgres.py` lazily inside
`build_backend`. Imported by `app/main.py`. Nothing else depends on it — the
library classes stay usable without any configuration.

## `app/openai.py`

**Purpose:** the second `LLMProvider`, and the one that shows the
protocol in `app/llm.py` is actually provider-agnostic — adding a
hosted API behind the cache changed no line anywhere else.

- **`class OpenAIProvider`** — one POST to `/chat/completions` with a
  bearer token. Same config ordering as `OllamaProvider` (constructor
  argument, then env var, then default), so
  `SEMCACHE_OPENAI_MODEL=gpt-4o` switches models with no code change.
  `base_url` is configurable because Azure, Together, Groq, vLLM and
  Ollama's own compatibility endpoint all speak this request shape.
- **`_status_message`** — turns an HTTP error into something
  actionable. 401 and 429 are overwhelmingly the two that happen, and
  the status code alone doesn't distinguish "bad key" from "revoked
  key", or "out of quota" from "too fast" — so the message OpenAI puts
  in `error.message` is surfaced.
- **`_extract_text`** — pulls the completion out, raising on an
  unexpected shape rather than caching `None`.

**Non-obvious bits:**
- **Written with `httpx`, not the `openai` SDK.** The SDK gives retries,
  streaming and typed errors, none of which this uses, for a seventh
  direct dependency. See `docs/decisions.md`.
- **The API key is read inside `call()`, not `__init__`.** So a key
  exported after the provider is constructed still works, and
  `OpenAIProvider()` is usable as a default argument. The cost is that a
  missing key surfaces one call later than it could.
- **A null `content` raises rather than being cached.** A refusal or a
  tool call returns `content: null`. An empty string cached under a
  prompt is served again for every later paraphrase of it — the one
  place the cache can make things actively worse rather than merely
  fail to help.
- **Never run against the real API.** There is no key on this machine.
  `tests/test_openai.py` covers request shape, auth header, 401/429/timeout
  and malformed responses against `httpx.MockTransport`; it cannot cover
  a wrong assumption about what the live service returns.

**Connections:** imports `LLMError` from `app/llm.py` and `httpx`.
Used by `examples/openai_demo.py` and `tests/test_openai.py`. Not
imported by `app/main.py` — the service never calls an LLM; only the
examples do.

## `app/main.py`

**Purpose:** the FastAPI app — turns HTTP requests into calls on a single
shared `Cache` instance.

- **`settings = Settings()`**, **`cache = build_cache(settings)`** and
  **`app = FastAPI(lifespan=lifespan)`** are module-level
  globals. As of increment 12 the cache is built from configuration rather than
  hardcoded, so which backend, threshold and capacity the service runs with is an
  environment decision — with nothing set, the defaults reproduce the previous
  `Cache()` behaviour exactly. There's exactly one cache for the whole process (no
  per-request or per-user instance) — appropriate for v1 since there's no
  multi-tenancy yet. `cache` is now defined *above* `app` because the lifespan
  handler closes over it.
- **`lifespan`** (increment 5) — an `@asynccontextmanager` passed to
  `FastAPI(...)`: everything before `yield` runs at startup
  (`cache.load_snapshot`), everything after at shutdown
  (`cache.save_snapshot`). This is the current FastAPI API;
  `@app.on_event("startup")` does the same job but is deprecated.
  **`SNAPSHOT_PATH`** is a module-level global rather than being passed
  inline, so tests can `monkeypatch.setattr(main, "SNAPSHOT_PATH", ...)`
  to redirect it at a `tmp_path`. It comes from
  `settings.effective_snapshot_path` and is `None` when snapshotting is off —
  the default for the Postgres backend — in which case both halves of the
  lifespan skip it.
  - The limitation worth knowing: the shutdown half only runs on a *graceful*
    stop. A `SIGKILL`, an OOM kill, or a hard crash loses everything written
    since the process started. Closing that gap means a write-ahead log —
    see `future-work/storage.md`.
- **Pydantic models** (`StoreRequest`, `LookupRequest`, `LookupResponse`,
  `StatsResponse`, and increment 4's `LatencyStatsResponse` /
  `LatencyBreakdown`) define the exact shape of request/response JSON.
  FastAPI uses these for automatic validation (a malformed body gets
  rejected with a 422 before the route function even runs) and for
  generating the OpenAPI schema — nothing here is decorative.
  `LookupResponse` now also carries `match_type` (`"exact"` /
  `"semantic"` / `None`) and `similarity`, mirroring `Cache.lookup`'s
  `LookupResult` field-for-field, so the matching mechanism introduced
  in increment 2 is visible over HTTP, not just internal to `Cache`.
- **`PUT /cache`** (`store`) — validates the body against `StoreRequest`,
  calls `cache.put(...)`, returns `{"stored": True}`. Uses `PUT` rather
  than `POST` because storing is idempotent (storing the same pair twice
  has the same effect as storing it once) — that's the actual semantic
  difference the HTTP verb is meant to signal, not just a naming choice.
  As of increment 2, this call now also computes an embedding
  internally (inside `cache.put`) — invisible to this route, since that
  work lives in `Cache`.
- **`POST /cache/lookup`** (`lookup`) — takes a prompt, calls
  `cache.lookup` (renamed from `get` in increment 2), and copies every
  field of the returned `LookupResult` into a `LookupResponse` 1:1. This
  is `POST`, not `GET`, because a lookup here has a side effect (it
  increments hit/miss counters), and a request body is also the more
  natural way to send an arbitrarily long prompt string than a query
  parameter.
- **`GET /stats`** (`stats`) — read-only snapshot, assembled fresh on every call
  (nothing is cached or precomputed). As of increment 4 it reports `size`,
  `max_size`, `hits`, `misses`, `hit_rate`, `evictions`, and a nested `latency`
  object with `overall` / `exact` / `semantic` / `miss`, each carrying a `count`
  and a `mean_ms` (`null` when that bucket has seen no lookups). `max_size` is
  configuration rather than measurement, included because `evictions` can't be
  interpreted without knowing the capacity it's relative to.
  - **`LatencyBreakdown` names its four buckets as explicit fields** rather than
    being a `dict[str, LatencyStatsResponse]`. Both work, but a dict serializes
    to `additionalProperties` in the OpenAPI schema, which tells a reader of
    `/docs` nothing about which keys actually exist. For an endpoint whose only
    job is being read, the four named fields are the better documentation.
  - **`_latency()`** is a small module-level helper converting a `Cache`-side
    `LatencyStats` dataclass into its `LatencyStatsResponse` pydantic
    counterpart — the same dataclass-to-model mirroring `LookupResult` →
    `LookupResponse` already does, factored out because it's applied four times.

**Connections:** imports `Cache` and `LatencyStats` from `app.cache` (the
latter only as a type annotation for the `_latency()` helper). Imported by
`tests/test_api.py` (`from app.main import app, cache`) — the test module
reaches into the same module-level `cache` object to reset it between
tests, since otherwise state would leak across test functions.

**Non-obvious bits:** `TestClient` only runs lifespan handlers when it's used
as a context manager (`with TestClient(app) as c:`). `tests/test_api.py` builds
a module-level `client = TestClient(app)` instead, so the other tests never
trigger startup or shutdown — which is what stops every test run from loading
and writing snapshot files as a side effect. The one test that does exercise
lifespan opts in with the `with` form and redirects `SNAPSHOT_PATH` to a
`tmp_path` first.

Because `cache` is a module-level singleton, tests
that hit the API (`tests/test_api.py`) must reset it themselves between
tests (see that file's `reset_cache` fixture) — there's no per-request
isolation built into the app itself. That fixture has to grow every time
`Cache` gains state: increment 4 added `evictions` and the three
`LatencyStats` buckets to it. A `Cache.reset_stats()` method would shrink the
fixture, but it would be production code with only test callers, so the
fixture reaches into the attributes directly instead.

## `benchmarks/workload.py`

**Purpose:** the data the increment 6 benchmark runs against — a curated corpus
of prompts plus the logic that turns it into a request trace. Kept separate from
the runner so the corpus can be extended without touching measurement code.

- **`class Cluster`** (frozen dataclass) — one question asked several ways: an
  `id`, a `canonical` phrasing, and a tuple of `paraphrases`. Every member of a
  cluster should legitimately be served the same cached answer, which is what
  makes the cluster ID usable as ground truth.
- **`CLUSTERS`** — 25 hand-written clusters across programming, cooking, health,
  travel, finance, science and history, each with three real rewordings. Written
  by hand rather than generated; see `docs/decisions.md` for why templates would
  have produced a meaningless hit rate.
- **`DISTINCT_PROMPTS`** — 42 one-off prompts belonging to no cluster. The first
  16 are deliberately **adversarial**: near-identical wording with different
  correct answers ("center a div horizontally" / "vertically", "what year did
  WWI begin" / "what year did WWII end"). These are the false-positive
  generators, and both of those pairs did in fact produce false positives at the
  0.8 threshold.
- **`class Request`** (frozen dataclass) — one entry in the trace: the `prompt`,
  its `cluster_id`, and `kind` — the *intended* outcome (`novel`,
  `exact_repeat`, or `paraphrase`) given what the trace has already issued. The
  benchmark compares this label against what actually happened.
- **`build_trace(n_requests, seed, ...)`** — generates the trace. Cluster
  popularity is Zipf-weighted (`1/rank**alpha`) rather than uniform, because
  real cache traffic is skewed and uniform sampling would understate the
  achievable hit rate. `kind` is assigned during generation by tracking which
  prompts and which clusters have been seen: the first sighting of anything is
  `novel` and must miss.

**Non-obvious bit:** a distinct prompt's `cluster_id` is `distinct::<index>`,
making each one its own singleton cluster. That is what lets a hit between two
merely-similar one-offs register as a false positive rather than passing
silently.

**Connections:** imported only by `benchmarks/run_benchmark.py`. Depends on
nothing in `app/`.

## `benchmarks/run_benchmark.py`

**Purpose:** runs the workload through a real `Cache` and reports hit rate,
correctness, latency per path, and LLM calls avoided versus a no-cache baseline.
Run from the repository root: `python benchmarks/run_benchmark.py`. Takes
`--requests`, `--seed`, `--threshold`, `--max-size`, `--llm-latency-ms` and
`--no-sweep`. Completes in about seven seconds.

It runs in **two phases**, because they need different things from the embedder:

1. **Headline run** — a real `Cache` with the real embedder at the configured
   threshold. Every latency figure in the report comes from here.
2. **Threshold sweep** — the same trace replayed at 13 thresholds with a
   memoizing embedder, so each unique prompt is embedded once instead of once
   per replay. Only hit rate and correctness are reported; the report says
   explicitly that latency there is meaningless.

- **`class MemoizingEmbedder`** — wraps a real `EmbeddingProvider` and caches vectors by
  text, exposing the same `embed()` / `name` shape. Nine lines, and the first
  time the `EmbeddingProvider` protocol from increment 2 has been used for something
  other than a test — it is injected via the existing `Cache(embedder=...)`
  parameter, with no change to `app/`.
- **`class Outcome`** — what actually happened for one request: the `Request`,
  the `match_type`, the `similarity`, the `served_cluster`, and elapsed time.
  `false_positive` is a property: a hit whose served cluster differs from the
  request's, i.e. the cache confidently returned the wrong answer.
- **`_answer_for(cluster_id)` / `_cluster_of(response)`** — the stand-in for an
  LLM call encodes the cluster ID into the stored response (`answer::<id>`), so
  a later hit reveals *which* entry matched. This is the trick that makes
  false-positive detection possible without `LookupResult` exposing the matched
  key, and therefore without changing production code.
- **`run_trace(trace, threshold, max_size, embedder)`** — replays the trace
  through a fresh `Cache` using the real wrapper pattern (look up; on a miss,
  call the "LLM" and `put` the result). Returns the cache, the outcomes, and the
  total time spent in `put`, which is real overhead paid on every miss.
- **`report_headline(...)` / `report_sweep(...)`** — the printed report.
  Per-path latency means come from `cache.latency` (increment 4's buckets);
  percentiles come from the runner's own samples, since `LatencyStats`
  deliberately stores only a count and a sum.

**Non-obvious bits:**
- LLM calls avoided is arithmetically identical to hit rate — every miss is
  exactly one call. The report says so rather than presenting them as two
  findings. The wall-clock comparison is the part that carries real
  information, because it also charges the cache for its overhead on misses.
- `--llm-latency-ms` (default 800) is the **only assumed number** in the
  report; everything else is measured. The report labels it as such.
- The benchmark surfaced that a miss embeds its prompt twice — once in
  `lookup()`, once again in `put()` — measured at 16.3 ms + 16.4 ms. Left
  unfixed deliberately: that is a change to `Cache`, not to a benchmark.

**Connections:** imports `Cache`, `SIMILARITY_THRESHOLD` and `DEFAULT_MAX_SIZE`
from `app.cache`, `EmbeddingProvider` and `get_default_embedder` from `app.embeddings`,
and the corpus from `benchmarks/workload.py`. Inserts the repository root on
`sys.path` so `app` resolves when the file is run directly as a script. Nothing
imports it.

## `examples/`

Three scripts, each showing something the others don't. See
[`examples/README.md`](../examples/README.md) for what each needs to run.

| script | shows | verified |
| --- | --- | --- |
| `live_demo.py` | a miss vs. a hit against a real model | ✅ 326x / 1021x |
| `postgres_demo.py` | the cache **outliving the process** | ✅ run 2 answers from run 1's rows |
| `openai_demo.py` | a hosted API behind the cache | ❌ never run |

`postgres_demo.py` is the one that justifies increment 11's database
backend: `live_demo.py` shows a hit within one process, which the
in-memory backend does perfectly well. Run twice, it makes zero model
calls on the second run and answers both prompts from rows a
previous process wrote.

`openai_demo.py` has never been run — there is no OpenAI key on this
machine. It fails with an actionable message rather than a traceback
when the key is absent, which *is* verified.

## `examples/live_demo.py`

**Purpose:** demonstrate a cache hit against a real LLM, with measured numbers
rather than claimed ones. Run from the repository root:

```
python examples/live_demo.py
python examples/live_demo.py --model llama3.2:3b
SEMCACHE_LLM_MODEL=llama3.2:3b python examples/live_demo.py
```

Sends `PROMPT`, which misses and triggers a real Ollama call, then sends
`PARAPHRASE`, which is served from cache with no LLM call. Prints a latency
breakdown for both and the resulting speedup.

- **`PROMPT` / `PARAPHRASE`** — "Why do we dream when we sleep?" and "What is
  the reason humans dream during sleep?", **measured** at 0.9287 similarity.
  Chosen from seven candidates, three of which scored below the 0.8 threshold
  despite reading like obvious paraphrases to a human. The comment above them
  records this and says to re-measure rather than lower the threshold if the
  pair is ever swapped — see the increment 7 build-log entry.
- **`ask(cache, provider, prompt, step, expecting)`** — runs one request through
  the real wrapper pattern (look up; on a miss call the LLM and `put`), printing
  the outcome and timing each stage separately. Returns elapsed ms and whether
  the LLM was actually called, which is what the summary counts.
- **`_excerpt(text)`** — wraps and truncates an answer so both responses can be
  eyeballed as identical without flooding the terminal.

**Non-obvious bits:**
- The miss path prints `cache lookup`, `LLM call` and `cache store` as separate
  lines rather than one total, so the cache's own overhead on a miss stays
  visible instead of being quietly netted off — the same honesty the increment 6
  benchmark applies.
- Printed output uses ASCII hyphens, not em-dashes: the latter mangle when the
  output is piped through tools in a Windows shell, and a demo is the one place
  where rendering everywhere beats typography.
- Measured results at time of writing: llama3.2:1b, 6,965.7 ms miss vs 21.4 ms
  hit (326x); llama3.2:3b, 24,860.5 ms vs 24.4 ms (1021x).

**Connections:** imports `Cache` and `SIMILARITY_THRESHOLD` from `app.cache`,
and `LLMError` / `LLMProvider` / `OllamaProvider` from `app.llm`. Inserts the
repository root on `sys.path` so `app` resolves when run directly as a script,
the same as `benchmarks/run_benchmark.py`. Nothing imports it.

## Deployment and CI files (`Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.github/workflows/ci.yml`)

Not Python, but they are how the project actually runs, so they belong here.
Added in increment 13.

- **`Dockerfile`** — single-stage on `python:3.13-slim`. Three lines carry
  almost all the value: installing torch from the **CPU wheel index** (a plain
  `pip install torch` pulls ~2 GB of unused CUDA libraries), **baking the model
  weights** at build time so cold starts need no network, and setting
  `OMP_NUM_THREADS` (torch otherwise spawns a thread per core per worker, and
  workers then contend). Runs as a non-root user. Measured: **2.34 GB**, 7m15s
  cold build, of which torch alone is 750 MB.
  - `HF_HUB_OFFLINE=1` is set **after** the model download, not in the opening
    `ENV` block. `ENV` applies to later build steps, so declaring it early
    blocks the download that offline operation depends on — which is exactly how
    the first build failed.
- **`.dockerignore`** — excludes `.venv` above all. The virtualenv is 1.1 GB
  while the repository is under 1 MB, so without this every build uploads the
  venv to the daemon before doing anything.
- **`docker-compose.yml`** — `db` (`pgvector/pgvector:pg16`, named volume,
  `pg_isready` healthcheck) and `api` (built locally, published on 8000).
  - `depends_on: condition: service_healthy` matters because `app/main.py`
    builds its cache at *import* time, which for the Postgres backend means
    connecting and running `CREATE EXTENSION`. Waiting for merely "started"
    would crash-loop the api on a cold start.
  - **The db port is deliberately unpublished.** The api reaches it as
    `db:5432` on the compose network, and publishing would collide with the
    local Postgres on 5432 and the increment 11 test container on 5433. A
    commented-out `5434:5432` documents how to get host access.
  - The api healthcheck hits `/stats` and so conflates liveness with readiness;
    the proper split is noted in `docs/future-work/deployment.md` and
    `docs/decisions.md` rather than silently ignored.
  - Every setting flows through increment 12's `SEMCACHE_*` variables, so no
    application code exists to support "running in Docker".
- **`.github/workflows/ci.yml`** — runs the full suite on every pull request and
  on pushes to `main`/`develop`. A `pgvector/pgvector:pg16` **service container**
  supplies `SEMCACHE_TEST_POSTGRES_DSN`, so CI runs all 125 tests rather than the
  100 a database-less checkout gets.
  - Installs from the **CPU wheel index**, same as the Dockerfile — otherwise
    every cache miss downloads ~2 GB of CUDA libraries the runner never uses.
  - Caches pip and `~/.cache/huggingface`; without the second, every run
    re-downloads the ~90 MB model and CI depends on huggingface.co.
  - `concurrency` with `cancel-in-progress`, since installing torch dominates
    each run.
  - Runs `python -m app.config` before the tests, so a log opens with the
    resolved configuration and a malformed environment fails fast.
  - **`tests/test_storage.py` fails rather than skips when `CI` is set and no
    DSN is present.** A silent skip reads like a pass, so a service container
    that failed to start would otherwise leave CI green with a quarter of the
    storage coverage missing. See `docs/decisions.md`.

## `tests/`

Five modules, 79 tests, none of which require Ollama, a network connection, or a
running server. They *do* load the real embedding model once per session — that
is deliberate (see below) and is why the suite takes ~30 s rather than being
instant.

### `tests/test_storage.py`

Conformance tests for the `StorageBackend` contract (increment 10): get/put
round trips, recency and eviction ordering, `search` behaviour, `restore`,
`clear`, and the mapping dunders. As of increment 11 these run against **both**
`InMemoryBackend` and `PostgresBackend` — 25 tests x 2 backends. The Postgres
parameter calls `pytest.skip()` unless `SEMCACHE_TEST_POSTGRES_DSN` is set, so a
checkout with no database still passes (79 passed, 25 skipped) rather than
looking broken.

**Non-obvious bits:** every assertion runs through a `backend` fixture
parameterised over a `BACKENDS` list, so a second implementation is added to
that list rather than by writing new tests — the suite defines the *contract*,
not one class's behaviour. Vectors are hand-made orthonormal ones rather than
real embeddings, which makes expected similarities exact (1.0 and 0.0) instead
of approximate.

Two tests pin behaviour that was previously accidental rather than decided:
`touch()` on an unknown key raises `KeyError` (rather than silently no-opping),
and `search()` breaks ties in favour of the *older* entry — a consequence of the
strict `>` comparison over oldest-first iteration, and precisely the kind of
thing a SQL backend's `ORDER BY ... LIMIT 1` would get wrong for free.

### `tests/test_cache.py`

The largest module: exact and semantic matching, hit/miss bookkeeping,
overwrite-on-duplicate, LRU eviction ordering, and the increment 4 latency
buckets. Drives `Cache` directly with no HTTP involved, which is why these tests
survived unchanged when the storage went from `dict` to `OrderedDict` and when
`get()` became `lookup()`.

**Non-obvious bit:** the paraphrase tests use real `sentence-transformers`
vectors rather than mocks. A test asserting that "What is the capital of
France?" and "What's the capital city of France?" score above the threshold is a
genuine check on the matching logic; with faked vectors it would only assert
that a mock returns what it was told to. The cost is the model load, and it is
worth paying.

**Latency tests assert on counts and bucket routing only** — never on
wall-clock thresholds. A test asserting "an exact hit takes under 1 ms" passes
locally and fails on a loaded CI box for reasons unrelated to the code.

### `tests/test_api.py`

The same behaviours through FastAPI's `TestClient`, plus the `/stats` response
shape and the startup/shutdown snapshot round trip.

**Non-obvious bits:** `client = TestClient(app)` is built at module level, and
`TestClient` only runs lifespan handlers when used as a context manager — so
these tests never trigger startup or shutdown, which is precisely what stops
every test run from reading and writing snapshot files as a side effect. The one
test that does exercise lifespan opts in with `with TestClient(app) as ...` and
redirects `SNAPSHOT_PATH` to a `tmp_path` first. The autouse `reset_cache`
fixture exists because `app.main.cache` is a module-level singleton with no
per-request isolation; it has to grow whenever `Cache` gains state.

### `tests/test_persistence.py`

Snapshot round trips: entries, exact embedding values, `float32` dtype, and LRU
ordering all surviving save/load — the ordering test reloads and then writes
past capacity, asserting the pre-snapshot oldest entry is the one evicted. Also
every rejection path: missing file, unparseable JSON, wrong schema version,
mismatched embedding model, wrong-length vector, and the guarantee that a failed
load leaves existing entries untouched. Uses `tmp_path` throughout, so no test
ever writes a snapshot into the repository.

### `tests/test_llm.py`

Config precedence (constructor argument beats `SEMCACHE_LLM_MODEL` beats the
module default), request body construction, and the translation of connection,
timeout and HTTP-status failures into `LLMError`.

**Non-obvious bit:** these never touch the network. `httpx.MockTransport` is
injected through `OllamaProvider(client=...)`, so the real request-building and
error-handling code runs against a stub. That is the reason the suite passes on
a machine with no Ollama installed, and the reason the `client` parameter exists
at all.
