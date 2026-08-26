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

## 2026-08-26 — Increment 2: embeddings + brute-force cosine similarity

**What:** Added `app/embeddings.py` (an `Embedder` protocol,
`SentenceTransformerEmbedder` using `all-MiniLM-L6-v2`, and a manual
`cosine_similarity` function). `Cache.put` now stores an embedding
alongside every response; `Cache.get` was renamed to `Cache.lookup` and
now does a two-tier search — an O(1) exact-string dict check first, then
a brute-force cosine-similarity scan over every stored embedding if no
exact match, returning a hit when the best score clears a threshold
(`0.8` by default). `POST /cache/lookup` now returns `match_type`
(`"exact"` / `"semantic"` / `null`) and `similarity` alongside `hit` and
`response`, so the matching mechanism is visible through the API, not
just internal to `Cache`.

**Why the two-tier design:** A pure brute-force cosine scan would still
correctly identify an identical repeated prompt (its embedding's cosine
similarity with itself is 1.0), so the exact-dict fast path isn't needed
for correctness — it's there to skip both the embedding-model inference
call and the O(n) scan whenever the literal string was already seen.
That's a real cost saving once the cache holds more than a handful of
entries.

**Why the embedder is injectable:** `Cache` takes an `Embedder` (a
protocol with a single `embed(text) -> np.ndarray` method) rather than
calling `sentence-transformers` directly, so swapping the embedding
source later — a different local model, an API-based one, eventually
mini-vllm — means writing one class, not touching `Cache`'s matching
logic. `app.embeddings.get_default_embedder()` lazily constructs and
caches a single `SentenceTransformerEmbedder`, so importing the module
doesn't eagerly load the model, and multiple `Cache()` instances (as in
the test suite) share one loaded model instead of reloading it per
instance.

**What I learned:** Wiring real `sentence-transformers` embeddings
straight into the tests (rather than mocking or faking the vectors) is
what makes the paraphrase/miss test cases actually mean something — a
test asserting "capital of France" paraphrases score above the threshold
and cake-recipe prompts don't is a real check on the matching logic, not
a check that a mock returns what I told it to. The tradeoff is the test
suite now needs the model loaded once at import time (~seconds on CPU),
which is the main reason the whole file's tests run in well under two
minutes but noticeably slower than increment 1's near-instant suite.
Also relearned a Windows-specific lesson the hard way: a background
`uvicorn` process from a previous session had never actually been
killed (a `kill %1` in a later, separate shell invocation doesn't reach
a job started in an earlier one) and was still listening on the port I
reused for manual testing, silently serving increment 1's response shape
underneath curl requests meant for the new code. Killing by PID via
`taskkill` — not by shell job number — is the reliable way to actually
stop a background dev server across tool calls.

## 2026-08-26 — Increment 3: LRU eviction

**What:** `Cache._store` changed from a plain `dict` to
`collections.OrderedDict`. `Cache.__init__` gained a `max_size` parameter
(default `DEFAULT_MAX_SIZE = 1000`). `put()` on a genuinely new key
checks size after inserting and, if now over `max_size`, evicts the
oldest entry via `popitem(last=False)` and increments a new `evictions`
counter. Both `put()` and `lookup()` (on exact *and* semantic hits) call
`move_to_end()` on the key involved, so "recently used" means recently
written *or* read, not just written.

**Why semantic hits also refresh recency:** the whole point of the
semantic layer is treating a paraphrase as equivalent to the prompt that
was actually stored. If only exact hits counted as "used," an entry
being hit constantly through paraphrases but never the identical string
would still get evicted as if nobody wanted it — directly undermining
why the semantic matching exists in the first place.

**What I learned:** `OrderedDict` makes this almost free to implement
correctly — `move_to_end()` and `popitem(last=False)` are both O(1), so
there was no need to hand-roll a doubly-linked list around the dict the
way a from-scratch LRU implementation usually requires. The one real
subtlety was that the eviction check has to run only after inserting a
*new* key, not after every `put()` — an overwrite `put()` on an existing
key doesn't grow the store, so checking size there would risk evicting
something on a call that didn't even add anything.

## 2026-08-26 — Increment 4: stats endpoint (hit rate, latency, evictions)

**What:** `GET /stats` now reports `max_size`, `evictions`, and a `latency`
breakdown alongside the existing `size`/`hits`/`misses`/`hit_rate`. `evictions`
already existed on `Cache` from increment 3 and just needed wiring through.
Latency is new: a `LatencyStats` dataclass (a `count` and a `total_ms`, with a
`mean_ms` property) tracked per outcome in `Cache.latency`, keyed `exact` /
`semantic` / `miss`, plus a derived `Cache.overall_latency`. The old `lookup()`
body was renamed `_lookup()` and `lookup()` became a thin wrapper that times the
call and files the result in the right bucket.

**Why the latency is measured in `Cache`, not the route:** timing inside the
FastAPI handler would fold in ASGI, pydantic validation, and JSON serialization
overhead, which measures the web server rather than the cache. Measuring inside
`Cache` also keeps it testable without HTTP, consistent with how the hit/miss
counters have worked since increment 1, and gives increment 6's benchmark the
number it actually wants.

**Why `lookup()` wraps `_lookup()`:** `_lookup()` has four return points. Timing
it in place would mean repeating a "record the elapsed time" line before each
one, and the first person to add a fifth branch would forget it. Wrapping means
there is exactly one place that records, and the bucket falls out of the result
that already exists — `result.match_type or "miss"` gives the three buckets with
no extra branching.

**What I learned:** bucketing by outcome turned out to matter far more than I
expected, and the first real measurement made the case better than the argument
did. An exact hit takes **0.015 ms**; a semantic hit takes **23.5 ms**. That is
a ~1,500x gap, because the exact path skips the embedding model entirely — which
is exactly what increment 2's two-tier design was for, now with a number
attached rather than a plausible-sounding rationale. The combined average across
both is 15.6 ms, and that number is actively misleading: no lookup takes 15.6
ms, and it would drop if traffic shifted toward repeated prompts *without the
cache getting any faster*. Averaging across a bimodal distribution describes
neither mode. Wrote that up properly in `concepts/latency-measurement.md`.

The other thing the measurement showed: at v1 scale the embedding call is ~99%
of a semantic lookup, and the brute-force cosine scan is nearly free. I had
half-assumed the scan was the expensive part. It isn't, and it won't be for a
long time — worth remembering before optimizing it.

Also had to fix a test that asserted exact dict equality on the `/stats`
response body. That assertion style was fine when the response had four fixed
integer fields, but latency means are wall-clock values that differ every run,
so it became field-by-field assertions. The latency tests deliberately assert on
counts and bucket routing only, never on elapsed-time thresholds — a test
asserting "an exact hit takes under 1 ms" would pass locally and fail on a
loaded machine for reasons having nothing to do with the code.
