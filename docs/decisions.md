# Decisions

Design tradeoffs as they were made, one paragraph each. Several entries below
defer a choice to "when there's real data" or "increment 6" — where that
deferral has a fleshed-out production answer, it's written up in
`future-work/README.md` rather than here, since this file records decisions
actually taken and that directory records ones deliberately not taken yet.

## Exact-match key comparison, no normalization (2026-08-24)

Increment 1's cache keys are compared byte-for-byte — no whitespace
trimming, no case-folding. The alternative considered was normalizing
prompts (trim + lowercase) before keying, which would let semantically
identical prompts like `"Hello"` and `"hello "` collide and hit. Rejected
for v1 to keep the increment's scope to exactly "exact match" and avoid
guessing at a normalization rule before real workload data (increment 6)
shows whether it would even matter. Worth revisiting if the benchmark
shows a lot of near-duplicate misses.

## Overwrite on duplicate PUT (2026-08-24)

Storing a prompt that's already cached silently overwrites the old
response rather than erroring or no-oping. This matches standard PUT
(idempotent "set this resource's value") semantics and avoids needing a
separate update endpoint later.

## Embedding source: local sentence-transformers over an API or a toy vector (2026-08-26)

Three real options for turning a prompt into a vector: a local
`sentence-transformers` model (`all-MiniLM-L6-v2`), a hosted embeddings
API (e.g. OpenAI `text-embedding-3-small`), or a dependency-free toy
vector (e.g. hashed bag-of-words). Chose local `sentence-transformers`.
The API route is more realistic for a "production" cache in front of a
hosted LLM, but it adds a per-request network call, a per-call cost, and
an API key dependency that would complicate every test run (mock vs.
live key). The toy vector has zero dependencies and is fully
deterministic, but wouldn't carry real semantic meaning — a test
asserting "capital of France" paraphrases score higher than unrelated
prompts would be meaningless with hashed bag-of-words vectors, and
proving the matching logic actually works is the point of this
increment. Local `sentence-transformers` gives genuine semantic vectors
with no network dependency at request time, at the cost of a heavy
install (`torch`) and a one-time model download.

## Similarity threshold: 0.8, treated as a placeholder (2026-08-26)

`SIMILARITY_THRESHOLD = 0.8` in `app/cache.py` is a guess, not a tuned
value — chosen because it comfortably separates the paraphrase pairs
and unrelated pairs used in this increment's tests, not because 0.8 is
known to be correct for real traffic. Real tuning happens in increment 6
(benchmark against real workload data with measured hit rate). Exposed
as a `Cache.__init__` parameter so it's easy to override per-instance
without a config system, which would be premature before there's data
to tune against.

## Two-tier lookup: exact dict fast path before brute-force cosine scan (2026-08-26)

`Cache.lookup` checks the exact-match dict before falling back to a
brute-force cosine-similarity scan, even though the scan alone would
still find an identical repeated prompt (self-similarity is 1.0 or
extremely close to it). The fast path exists purely for cost: it skips
the embedding-model inference call and the O(n) scan entirely for any
prompt seen verbatim before. Rejected alternative: always embed and
scan, which is simpler (one code path) but pays the embedding cost on
every single lookup, including exact repeats — and exact repeats are
presumably the common case for a cache.

## Embedder is injectable via a protocol, not called directly (2026-08-26)

`Cache` depends on an `Embedder` protocol (`embed(text) -> np.ndarray`)
rather than importing and calling `sentence-transformers` functions
directly. The alternative — `Cache` hardcoding calls to the
`SentenceTransformerEmbedder` — is less code today, but this project's
own goal list includes swapping in a different embedding source later
(a different model, an API-based one, eventually mini-vllm in increment
7), and revisiting `Cache`'s internals for that swap would risk touching
the matching logic that's supposed to stay stable. The injection point
is a single-method protocol, not a config system or plugin registry —
enough indirection to make the swap a new class, not a rewrite, without
building machinery nothing has asked for yet.

## LRU via `OrderedDict`, not a hand-rolled linked list (2026-08-26)

`Cache._store` is a `collections.OrderedDict` rather than a plain `dict`
plus a separate doubly-linked list tracking access order (the textbook
"implement LRU from scratch" approach). `OrderedDict` already maintains
insertion order internally and exposes `move_to_end()` and
`popitem(last=False)`, both O(1) — exactly the two primitives an LRU
needs (mark-as-recently-used, evict-oldest). Writing a manual linked
list on top of a hash map would be reimplementing what `OrderedDict`
already does correctly, for no benefit at v1 scale. This isn't "import a
cache library" (per `CLAUDE.md`) — `OrderedDict` is a general-purpose
stdlib container with no eviction policy of its own; the LRU policy
itself (when to evict, what counts as "used") is still implemented here.

## Capacity is a count of entries, not memory size (2026-08-26)

`max_size` bounds the number of stored prompt→response pairs, not bytes
of memory. The alternative — capping total memory (response text size +
embedding vector size) — is more accurate to what actually matters (an
OOM risk), but requires estimating per-entry memory cost, which varies
with response length and isn't worth guessing at before real workload
data exists (increment 6). Count-based capacity is simpler, predictable
in tests, and consistent with `SIMILARITY_THRESHOLD`'s precedent:
default to something reasonable now, revisit with real measurements
later.

## Semantic hits refresh LRU recency, same as exact hits (2026-08-26)

A cache entry counts as "used" — and is protected from eviction — when
it's returned via a semantic (paraphrase) hit, not only an exact-string
hit. The alternative (only exact hits refresh recency) is simpler to
reason about, but would undermine the semantic layer's purpose: an entry
being hit constantly through paraphrases but never the identical string
would still look "cold" and get evicted, even though it's clearly the
most valuable entry in the cache. Implementing this required changing
the brute-force scan in `lookup()` to track the matched *key* (via
`self._store.items()`), not just the matched `CacheEntry`, since
`move_to_end()` needs a key.

## Latency measured inside `Cache`, not in the FastAPI route (2026-08-26)

Lookup timing lives in `Cache.lookup`, not in the `/cache/lookup` handler in
`app/main.py`. Timing at the route would capture ASGI overhead, pydantic
validation, and JSON serialization along with the cache work — useful for
answering "how slow is the endpoint," useless for answering "how slow is the
cache," which is the question this project is actually asking. Measuring inside
`Cache` also keeps latency testable without going through HTTP (the same reason
the hit/miss counters have lived there since increment 1) and means increment
6's benchmark can read the numbers directly off a `Cache` instance. The cost is
that the reported figures exclude real overhead a client would experience, so
they are a lower bound on end-to-end latency, not a measure of it.

## Latency bucketed by outcome, not reported as a single average (2026-08-26)

`Cache.latency` keeps a separate `LatencyStats` for `exact`, `semantic`, and
`miss` lookups rather than one aggregate figure. The alternative — one mean over
all lookups — is simpler and produces a number that describes nothing. Measured:
an exact hit is 0.015 ms, a semantic hit is 23.5 ms, roughly a 1,500x
difference, because the exact fast path skips the embedding model. An average
over both (15.6 ms in that sample) matches no actual code path, and it moves
when the *traffic mix* changes rather than when the cache does — it would
improve simply from more repeated prompts, and could improve even while the
semantic path regressed. A statistic that responds to the workload instead of
the software isn't measuring the software. The bucket key needs no extra
branching: `result.match_type or "miss"` already distinguishes the three cases.
`overall` is still reported as a derived sum, since it's the first thing anyone
asks for, but it's the least informative of the four.

## Mean latency only, no percentiles yet (2026-08-26)

`LatencyStats` stores a `count` and a `total_ms` and divides on demand — O(1)
memory no matter how many lookups occur. This makes percentiles impossible: p95
and p99 cannot be recovered from a sum and a count, and they are what production
latency work usually cares about, since a mean hides a slow tail (99 lookups at
1 ms plus one at 500 ms averages to a reassuring 6 ms). Getting them requires
retaining a bounded sample deque or a bucketed histogram, both of which are more
memory and more code. Deferred because with the handful of lookups a test
performs, a "p99" is just the slowest single measurement — noise, not signal.
Increment 6's benchmark will generate enough samples for a tail to actually
exist, and that's the point at which percentiles start meaning something.

## `max_size` exposed in `/stats` alongside `evictions` (2026-08-26)

The stats response reports `max_size` even though it's configuration rather than
a measurement, because `evictions` is uninterpretable without it — "47
evictions" means something very different at capacity 50 than at capacity 5000.
Reporting the two together lets a reader judge whether the cache is
appropriately sized without a second source of truth. Minor precedent: `/stats`
is now a mix of measured state and configuration, which is a small departure
from it being purely a counter snapshot.

## Snapshot entries as an ordered list, not an object keyed by prompt (2026-08-27)

The JSON snapshot stores `entries` as a list of `{prompt, response, embedding}`
objects in LRU order, oldest first, rather than a single object mapping prompt
to entry. The object form is the more natural JSON shape and mirrors the
in-memory `OrderedDict` more directly, but LRU recency *is* the store's
ordering — losing it would silently change which entry gets evicted after a
reload. CPython dicts preserve insertion order and `json.load` reproduces it in
practice, so the object form would work today; it just makes correctness depend
on a CPython implementation detail rather than on anything the JSON spec
guarantees (object keys are explicitly unordered there). A list costs a slightly
more verbose file and makes the ordering a property of the format instead of a
lucky accident.

## Embeddings persisted, not recomputed on load (2026-08-27)

The snapshot stores each entry's vector rather than re-embedding prompts at
startup. Re-embedding would produce a much smaller, more readable file and
guarantee the vectors always match the current model — but it costs one
`encode()` call per entry, measured at ~23 ms in increment 4, so a full
1000-entry cache would need ~23 seconds of startup before serving anything.
That's slower than simply starting cold, which defeats the point of persisting
at all. Storing vectors makes startup a JSON parse instead. The price is file
size: as JSON float lists a 384-dim vector is ~8.5 KB versus 1.5 KB raw, putting
a full cache around 8.6 MB. Base64-encoding the raw bytes would cut that roughly
4x and was rejected because an unreadable snapshot is a bad trade for a project
whose goal is understanding what's happening; revisit if the file size starts
to matter.

## Counters reset on load, not persisted (2026-08-27)

`hits`, `misses`, `evictions`, and the latency buckets are not written to the
snapshot, so a reloaded cache reports its restored `size` alongside zeroed
traffic stats. Persisting them would give continuity across restarts, which
sounds useful until you consider what the numbers would then mean: a latency
mean spanning several process lifetimes — quite possibly several *code*
versions — summarizes a population that no longer exists. That's precisely the
"a statistic that responds to the workload instead of the software" problem
recorded in the increment 4 decisions and `concepts/latency-measurement.md`, so
building it in deliberately would be inconsistent. `size: 1000, hits: 0` is an
honest description of a freshly reloaded process.

## Snapshots carry embedding-model identity and are refused on mismatch (2026-08-27)

The snapshot header records `embedding_model` and `embedding_dim`, and
`load_snapshot` refuses a file whose model doesn't match the current embedder's
`name` — which is why `Embedder` gained a `name` attribute this increment.
Strictly this is guarding a bug nobody has hit, which normally argues for
leaving it out. The reason it earns its place anyway is the failure mode: cosine
similarity between vectors from two different models returns a perfectly
plausible number in `[-1, 1]` that encodes nothing. Nothing raises, no dimension
check fires (MiniLM and bge-small are both 384-dimensional), and no test fails —
the cache just starts returning confidently-scored wrong answers. A silent
correctness failure is worth five lines of insurance in a way that a loud one
isn't.

## A bad snapshot degrades to an empty cache instead of failing startup (2026-08-27)

Missing, unparseable, version-mismatched, and model-mismatched snapshots all log
a warning, leave the store untouched, and return 0 rather than raising. The
alternative — refuse to start on a corrupt snapshot — is the right call for a
database, where the file is the only copy of the data. It's the wrong call here
because cache contents are regenerable by definition: the worst case of starting
cold is some extra LLM calls, while the worst case of refusing to boot is an
outage. The load also builds the new store completely before assigning it, so a
failure partway through leaves whatever was already cached intact rather than
half-replaced. What is *not* acceptable is doing any of this quietly, hence the
log line on every rejection path.

## Snapshot trimmed to `max_size` on load (2026-08-27)

Loading a snapshot written under a larger capacity drops the oldest entries
until the store fits the current `max_size`. Skipping this would leave the cache
persistently over its own stated limit, and it wouldn't self-correct in any
reasonable time: `put()` evicts at most one entry per new key, so a 2000-entry
snapshot loaded into a 1000-entry cache would need a thousand writes to come
back into range. Treated as an invariant to maintain rather than a feature to
add. The trim deliberately does *not* increment `evictions`, which counts
eviction caused by live traffic — a load-time adjustment isn't that, and folding
it in would make the counter mean two different things.
