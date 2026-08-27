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

## `app/embeddings.py`

**Purpose:** the only place that knows how to turn text into a vector,
and how to compare two vectors. Kept separate from `app/cache.py` so the
cache's matching *logic* (exact-then-semantic, threshold, bookkeeping)
doesn't depend on which embedding model produced the vectors.

- **`Embedder`** (a `typing.Protocol`) — the contract `Cache` actually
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
  that doesn't supply its own `Embedder` shares that one loaded model
  instead of each paying the load cost separately (this matters for
  tests, which construct many `Cache()` instances in one process).
- **`cosine_similarity(a, b)`** — the raw formula (`dot(a, b) /
  (‖a‖ × ‖b‖)`), implemented by hand with `numpy` rather than calling a
  library's built-in distance function. See
  `docs/concepts/cosine-similarity.md` for why this formula and not
  Euclidean distance.

**Non-obvious bit:** `get_default_embedder()` mutates a module-level
global (`_default_embedder`) the first time it's called. This is the
standard lazy-singleton pattern, but it does mean the *first* call to
`embed()` anywhere in a process pays the one-time model-load cost
(visible as the "Loading weights" progress bar), while every call after
that is fast.

**Connections:** imported by `app/cache.py` only. Nothing else in the
project touches `sentence_transformers` directly — if the embedding
source ever changes, this is the one file that needs a new class.

## `app/cache.py`

**Purpose:** the cache itself — matching logic, LRU eviction, and
bookkeeping, kept separate from both the HTTP layer and the embedding
implementation.

### `class CacheEntry` and `class LookupResult` (dataclasses)

`CacheEntry` is what's actually stored per prompt: the `response` string
plus its `embedding` (computed once, at `put()` time, not recomputed on
every lookup). `LookupResult` is what `lookup()` returns — `response`,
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
available — percentiles can't be recovered from a sum and a count. See
`docs/decisions.md` for why that tradeoff was taken for now, and
`docs/concepts/latency-measurement.md` for what a mean hides.

### `class Cache`

Holds an `OrderedDict[str, CacheEntry]` (still keyed by exact prompt
string, for the fast path below) plus `hits`/`misses`/`evictions`
counters, a `latency` dict of `LatencyStats` keyed by outcome, a
`threshold`, a `max_size`, and an injected `_embedder` (an
`Embedder`; see `app/embeddings.py`). The store is an `OrderedDict`
instead of a plain `dict` specifically so it can double as the LRU
recency tracker — `OrderedDict` preserves insertion order and lets that
order be rearranged in O(1), which is exactly what "least recently used"
needs. See `docs/decisions.md` for why this over a hand-rolled linked
list.

- **`__init__(embedder=None, threshold=SIMILARITY_THRESHOLD,
  max_size=DEFAULT_MAX_SIZE)`** — if no embedder is passed, falls back
  to the shared `get_default_embedder()` singleton rather than
  constructing a new one, so creating many `Cache()` instances (as the
  test suite does) doesn't reload the model each time. `threshold`
  defaults to `SIMILARITY_THRESHOLD = 0.8` and `max_size` defaults to
  `DEFAULT_MAX_SIZE = 1000` — both explicit, documented placeholders
  (see `docs/decisions.md`), not tuned values, and both overridable per
  instance (tests use small `max_size` values like `1` or `2` to
  exercise eviction without writing hundreds of entries).
- **`put(prompt, response)`** — embeds the prompt via `self._embedder`
  and stores a `CacheEntry`. Still overwrite-on-duplicate (dict
  assignment does this for free), but now also calls
  `self._store.move_to_end(prompt)` unconditionally, so a `put()` —
  whether it's a fresh key or an overwrite — always marks that key as
  most-recently-used. Eviction is checked *only* when the key was new
  (`is_new_key`, captured before the insert): if the store is now over
  `max_size`, `self._store.popitem(last=False)` removes the oldest
  (least-recently-used) entry and `self.evictions` is incremented. The
  `is_new_key` check matters because an overwrite doesn't grow the
  store, so checking size there could evict something on a call that
  added nothing.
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
- **`_lookup(prompt)`** — the actual two-tier search, unchanged from increment 3
  apart from the rename, with recency side-effects on both branches:
  1. Exact-dict check first (`self._store.get(prompt)`) — `O(1)`. On a
     hit, `self._store.move_to_end(prompt)` marks it as just-used, and
     `similarity` is hardcoded to `1.0` rather than actually computed,
     since there's nothing to compute (the string matched a stored
     string). This also means an exact-match lookup never calls the
     embedder at all.
  2. If no exact match and the store isn't empty, embeds the query
     *once* and brute-force-scans every stored `(key, CacheEntry)` pair
     (iterating `.items()`, not just `.values()`, specifically so the
     *key* of the best match is available afterward), computing
     `cosine_similarity` against each and keeping the best. If the best
     score is `>= self.threshold`, it's a `"semantic"` hit —
     `self._store.move_to_end(best_key)` marks the *matched entry*
     (not the query string, which isn't a key) as just-used. Otherwise
     it's a miss — the best score found is still returned as
     `similarity` even on a miss, so a caller can see *how close* the
     nearest entry was, but a miss never touches recency, since nothing
     was actually used.
  Every branch updates `hits` or `misses` exactly once, same principle
  as increment 1's `get()` (bookkeeping lives in one place, can't be
  forgotten by a caller). Semantic hits refreshing recency (not just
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
  buckets exist. `docs/concepts/latency-measurement.md` covers this properly.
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

**Connections:** imports `Embedder`, `cosine_similarity`, and
`get_default_embedder` from `app/embeddings.py`, and `OrderedDict` from
the stdlib `collections`. Imported by `app/main.py` (`from app.cache
import Cache`) and directly by `tests/test_cache.py`.

## `app/main.py`

**Purpose:** the FastAPI app — turns HTTP requests into calls on a single
shared `Cache` instance.

- **`app = FastAPI(lifespan=lifespan)`** and **`cache = Cache()`** are both
  module-level globals. There's exactly one cache for the whole process (no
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
  to redirect it at a `tmp_path`.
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
