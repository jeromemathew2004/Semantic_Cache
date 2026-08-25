# Build Log

## 2026-08-24 — Increment 1: FastAPI skeleton + exact-match cache

**What:** FastAPI app (`app/main.py`) backed by a `Cache` class
(`app/cache.py`) storing prompt→response pairs in a plain dict, keyed by
exact string match. Three endpoints: `PUT /cache` to store, `POST
/cache/lookup` to look up, `GET /stats` for size/hits/misses/hit_rate.

**Why exact-match first:** Before adding embeddings and similarity
scoring (increment 2), get the request/response plumbing and hit/miss
bookkeeping right against the simplest possible matching rule. Anything
that's wrong here would be much harder to isolate once cosine similarity
is in the mix.

**What I learned:** Splitting the cache logic (`Cache`) from the HTTP
layer (`app/main.py`) let the test suite cover hit/miss/overwrite
semantics directly, without going through FastAPI at all — those tests
will keep working unchanged even after the internal storage becomes
something other than a dict.
