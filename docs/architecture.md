# Architecture

Living reference of every Python file in the project. Updated whenever a
file is added, removed, or meaningfully changed — see the rule in
`CLAUDE.md`.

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
  depends on: anything with an `embed(text) -> np.ndarray` method. Using
  a `Protocol` instead of an abstract base class means a new embedder
  doesn't need to inherit from anything, just match the method
  signature — structural typing, not nominal.
- **`class SentenceTransformerEmbedder`** — the only implementation so
  far. Wraps a `sentence_transformers.SentenceTransformer` (model:
  `all-MiniLM-L6-v2`) and exposes it through `embed()`. The model is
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

### `class Cache`

Holds an `OrderedDict[str, CacheEntry]` (still keyed by exact prompt
string, for the fast path below) plus `hits`/`misses`/`evictions`
counters, a `threshold`, a `max_size`, and an injected `_embedder` (an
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
- **`lookup(prompt)`** — the two-tier search, now with recency
  side-effects on both branches:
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

**Non-obvious bits:**
- The exact-dict fast path isn't required for *correctness* — the
  brute-force scan alone would still find an identical prompt, since its
  cosine similarity with itself is 1.0 (or numerically indistinguishable
  from it). It exists purely to skip paying for an embedding call and an
  `O(n)` scan on every repeated exact prompt.
- Eviction is entry-count-based, not memory-based — `max_size` limits
  how many prompt→response pairs are stored, not how many bytes they
  take up. See `docs/decisions.md`.
- `evictions` is tracked now but not yet exposed over HTTP — `GET
  /stats` in `app/main.py` still only reports `size`/`hits`/`misses`/
  `hit_rate`. Wiring `evictions` (and latency) into that response is
  increment 4's job, deliberately left untouched here.

**Connections:** imports `Embedder`, `cosine_similarity`, and
`get_default_embedder` from `app/embeddings.py`, and `OrderedDict` from
the stdlib `collections`. Imported by `app/main.py` (`from app.cache
import Cache`) and directly by `tests/test_cache.py`.

## `app/main.py`

**Purpose:** the FastAPI app — turns HTTP requests into calls on a single
shared `Cache` instance.

- **`app = FastAPI()`** and **`cache = Cache()`** are both module-level
  globals. There's exactly one cache for the whole process (no per-request
  or per-user instance) — appropriate for v1 since there's no persistence
  or multi-tenancy yet (those are later increments). This also means the
  cache's state resets whenever the process restarts.
- **Pydantic models** (`StoreRequest`, `LookupRequest`, `LookupResponse`,
  `StatsResponse`) define the exact shape of request/response JSON.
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
- **`GET /stats`** (`stats`) — read-only snapshot of the cache's counters,
  assembled fresh from `cache.size` / `cache.hits` / `cache.misses` /
  `cache.hit_rate` on every call (nothing is cached or precomputed).

**Connections:** imports `Cache` from `app.cache`. Imported by
`tests/test_api.py` (`from app.main import app, cache`) — the test module
reaches into the same module-level `cache` object to reset it between
tests, since otherwise state would leak across test functions.

**Non-obvious bit:** because `cache` is a module-level singleton, tests
that hit the API (`tests/test_api.py`) must reset it themselves between
tests (see that file's `reset_cache` fixture) — there's no per-request
isolation built into the app itself.
