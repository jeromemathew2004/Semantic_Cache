# Architecture

Living reference of every Python file in the project. Updated whenever a
file is added, removed, or meaningfully changed — see the rule in
`CLAUDE.md`.

## `app/__init__.py`

Empty. Its only job is to make `app/` an importable package, so `app.cache`
and `app.main` can be imported as `app.cache` / `app.main` (which matters
for how `tests/` imports them, and how uvicorn is pointed at `app.main:app`).

## `app/cache.py`

**Purpose:** the cache itself, kept deliberately separate from the HTTP
layer.

### `class Cache`

The exact-match store for increment 1. Internally it's just a
`dict[str, str]` mapping a prompt string to its cached response, plus two
plain integer counters (`hits`, `misses`).

- **`put(prompt, response)`** — inserts or overwrites. There's no branch
  for "key already exists" because Python dict assignment already has
  overwrite semantics for free — a second `put()` on the same prompt just
  replaces the value. This is a deliberate choice (see
  `docs/decisions.md`), not an oversight: v1 doesn't distinguish "update"
  from "create".
- **`get(prompt)`** — looks up the prompt and, as a side effect, increments
  `hits` or `misses`. Bundling the counter update into the lookup (rather
  than having callers track hits/misses themselves) means there's exactly
  one code path that can get the accounting wrong, and the API layer can't
  forget to record a lookup.
- **`size`** (property) — `len(self._store)`. Exposed as a property rather
  than a plain attribute so callers can't accidentally reassign it out of
  sync with the real dict.
- **`hit_rate`** (property) — `hits / (hits + misses)`, guarded to return
  `0.0` before any lookups happen. Without the guard, the very first call
  to `GET /stats` on a fresh cache would raise `ZeroDivisionError`.

**Non-obvious bit:** `_store` is prefixed with an underscore to signal
"internal, don't touch directly" — callers are expected to go through
`put`/`get` so the hit/miss counters stay accurate. Nothing enforces this
in Python; it's a convention, not a guarantee.

**Connections:** imported by `app/main.py` (`from app.cache import Cache`)
and directly by `tests/test_cache.py`, which exercises it with no HTTP
layer involved at all.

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
- **`PUT /cache`** (`store`) — validates the body against `StoreRequest`,
  calls `cache.put(...)`, returns `{"stored": True}`. Uses `PUT` rather
  than `POST` because storing is idempotent (storing the same pair twice
  has the same effect as storing it once) — that's the actual semantic
  difference the HTTP verb is meant to signal, not just a naming choice.
- **`POST /cache/lookup`** (`lookup`) — takes a prompt, calls `cache.get`,
  and wraps the result (`str | None`) into a `LookupResponse` with an
  explicit `hit: bool` flag rather than making the caller infer "miss"
  from `response` being `null`. This is `POST`, not `GET`, because a
  lookup here has a side effect (it increments hit/miss counters), and a
  request body is also the more natural way to send an arbitrarily long
  prompt string than a query parameter.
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
