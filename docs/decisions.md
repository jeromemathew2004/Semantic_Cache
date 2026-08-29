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
recorded in the increment 4 decisions, so building it in deliberately would be
inconsistent. `size: 1000, hits: 0` is an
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

## Benchmark workload is hand-curated, not generated (2026-08-27)

The paraphrase clusters in `benchmarks/workload.py` are written by hand rather
than produced from templates. Generating them ("What is X?" -> "What's X?",
substituting subjects into a frame) would scale to thousands of prompts for
almost no effort, and was rejected because mechanical variants are trivially
easy for an embedding model to match: the resulting hit rate would measure the
template's regularity, not the cache's behaviour. Hand-writing caps the corpus
at roughly 100 distinct strings, which is small — but every paraphrase is a real
rewording with different structure and vocabulary, so a hit against one means
something. The distinct-prompt pool deliberately includes adversarial
near-misses (structurally near-identical prompts with different answers, e.g.
centering a div horizontally versus vertically) because that is where a semantic
cache actually fails, and a corpus of only obviously-unrelated negatives would
report a flattering false-positive rate.

## Benchmark trace uses a Zipf-skewed access pattern (2026-08-27)

Requests are sampled with cluster popularity weighted `1/rank`, not uniformly.
Uniform sampling is simpler and more obviously unbiased, but it does not
resemble cache traffic: real query distributions are heavily skewed toward a
small number of hot topics, and a cache's whole value depends on that skew. A
uniform trace would systematically understate the achievable hit rate. The cost
is that the headline hit rate is now a function of an assumed `zipf_alpha=1.0`,
so the absolute number is only as realistic as that assumption — which is why
the sweep and the relative comparisons matter more than the single figure.

## Hit rate is never reported without precision beside it (2026-08-27)

The benchmark reports false positives alongside every hit-rate figure, and the
threshold sweep prints the two as adjacent columns. This is a deliberate
constraint on the report's design rather than an extra feature: hit rate rises
monotonically as the threshold falls — 89% at 0.50 versus 79% at 0.90 — so a
hit rate quoted alone can be set to whatever number the author prefers by
loosening the threshold. Because the workload is curated, ground truth comes
free (every prompt's cluster is known by construction), so measuring precision
costs nothing beyond encoding the cluster ID in each stored response. The two
errors are not symmetric: a false negative costs money (an avoidable LLM call)
while a false positive costs correctness (a confidently wrong answer), which is
why the report never shows one number without the other.

## Measured: 0.70 outperforms the 0.80 threshold, not yet adopted (2026-08-27)

The sweep across three seeds shows 0.70 strictly dominating the current
`SIMILARITY_THRESHOLD = 0.8`: identical false-positive counts at both, with 2-3
percentage points more hit rate at 0.70. The cliff sits between 0.65 and 0.70,
where false positives roughly double. That makes 0.70 the knee — the lowest
threshold still holding precision above ~98%. **The constant has deliberately
not been changed.** The evidence comes from ~100 hand-written prompts of my own
authorship, which is a far weaker basis than live traffic, and the earlier
decision recording 0.8 as "a guess" should be replaced by a measurement I trust
rather than a better guess. The finding is recorded here so the change is a
one-line edit whenever there is real traffic to confirm it against.

## Benchmark's threshold sweep injects a memoizing embedder (2026-08-27)

The sweep replays the same trace at 13 thresholds. Re-embedding every prompt on
each replay would have dominated runtime for no benefit, since the vectors are
identical every time, so the sweep wraps the real embedder in a small memoizing
decorator and passes it to `Cache(embedder=...)`. Two alternatives were
rejected: reimplementing the matching logic inside the benchmark (which would
measure a copy of the cache rather than the cache), and caching vectors inside
`Cache` itself (production code changed to serve a benchmark). The headline run
deliberately uses the *real* embedder, since embedding cost is one of the things
being measured — memoized latency figures would be meaningless, and the report
says so where the sweep is printed.

## Benchmark runs against `Cache` directly, not over HTTP (2026-08-27)

`run_benchmark.py` imports and drives `Cache` rather than starting the FastAPI
app and issuing requests. Going through HTTP would measure something closer to
what a real client experiences, but it would fold ASGI, pydantic validation and
JSON serialization into every latency figure — the same reasoning that put
latency measurement inside `Cache` in increment 4. It also keeps the benchmark a
single process with no server lifecycle to manage. The tradeoff is that the
reported latencies are a lower bound on end-to-end client latency, not a
measure of it.

## Ollama as the LLM provider for this increment (2026-08-27)

Increment 7 integrates a live LLM through a local Ollama server rather than a
hosted API (OpenAI, Anthropic). The hosted route is more representative of what
a production cache actually sits in front of, and it is what the cost-savings
argument for this whole project is built on — but it bills per call, and this
increment involved running the same demo repeatedly while tuning prompts,
verifying similarity, checking output formatting, and re-running against two
models. Every one of those iterations would have been a charge, which creates
quiet pressure to test less. Ollama removes that pressure: unlimited local
iteration, no API key in the repo or in environment setup, no network
dependency, and no prompts leaving the machine. The tradeoff is that local
model latency is not comparable to a hosted API's (a 25-second llama3.2:3b
generation is far slower than most cloud endpoints), so the *absolute* numbers
in the demo overstate what a cloud-backed cache would save. The relative
mechanism — one call made instead of two — is identical either way.

## Default model llama3.2:1b, with 3b as a config-time override (2026-08-27)

`DEFAULT_MODEL = "llama3.2:1b"` because the default should optimise the
development loop, which is the thing done hundreds of times: 1b answers in
around 7 seconds, so running the demo or iterating on output formatting stays
fast. The 3b model takes about 25 seconds for the same prompt — much too slow to
sit in a tight edit-run cycle, but far better for demonstrating the point to
someone else, since it widens the measured gap from 326x to 1021x. Rather than
choosing between them, model selection resolves constructor argument, then
`SEMCACHE_LLM_MODEL`, then the module default, so the demo model is a config
decision at run time (`SEMCACHE_LLM_MODEL=llama3.2:3b python
examples/live_demo.py`) and not a code edit. Fast by default, dramatic on
request.

## `LLMProvider` protocol keeps cloud providers a one-class addition (2026-08-27)

`LLMProvider` declares only `name: str` and `call(prompt) -> str`. Nothing in it
is Ollama-shaped: no host, no `/api/generate` path, no `stream` flag, no
model-pull semantics — those all live inside `OllamaProvider`, behind the
interface. Adding `OpenAIProvider` or `AnthropicProvider` later therefore means
writing one class that sets `name` and implements `call`, with no change to the
protocol, the demo, or anything else. Because it is a `typing.Protocol` rather
than an ABC, a new provider does not even need to import from `app.llm` to
satisfy it — structural typing, the same choice made for `Embedder` in
increment 2. Only Ollama is implemented; providers nobody has asked for are not
built speculatively, and the point of the abstraction is that they don't need to
be. The known limitation: `call()` takes a bare prompt and returns a bare
string, so temperature, system prompts, token usage and streaming have nowhere
to go. Adding them later is a genuine breaking change to the signature — an
acceptable trade for now, and flagged rather than pre-solved.

## No module-level provider singleton, unlike `get_default_embedder()` (2026-08-27)

`app/embeddings.py` caches its embedder in a module global because loading model
weights costs seconds and must happen once per process. `app/llm.py`
deliberately does not mirror that: constructing an `OllamaProvider` allocates an
`httpx.Client` and nothing else, so caching it would save almost nothing while
introducing a real hazard — the first construction would freeze the resolved
model name, and a later change to `SEMCACHE_LLM_MODEL` would be silently
ignored. Consistency with a neighbouring module is worth something, but not when
the reason behind the pattern doesn't apply.

## README leads with measurements and states its limits explicitly (2026-08-27)

Two editorial choices in `README.md`, both deliberate. First, the measured
results appear before the description of what the project is: the live-demo
speedups, the benchmark hit rate, and the per-path latency split are things this
repository can demonstrate on demand, and they are more informative than another
paragraph asserting that caching is fast. Second, there is a "What this is not"
section covering single-process scope, brute-force O(n) search, the untuned
threshold, snapshot-only durability, absent auth, and the self-perpetuating
false-positive problem. The alternative — a README that only lists strengths —
reads better at a glance and is worse in every other respect, particularly for a
semantic cache, where the ability to return a *wrong* answer is the property
that separates it from an exact-match cache and therefore the first thing a
reader should be told. Every limitation listed links onward to
`future-work/`, so the section reads as scoping rather than apology.

## `StorageBackend` is synchronous (2026-08-28)

The storage protocol's methods are ordinary synchronous functions. Async is the
reflexive choice for anything network-backed, and it was the friction point
flagged before Phase 2 began as most likely to force a breaking change — the
Phase 2 plan requires that increment 9 be "a refactor, not a rewrite," with every
existing test passing unchanged, and converting `Cache.lookup`/`put` to
coroutines would change every caller and every test signature at once. It turns
out not to be necessary: `psycopg` and `redis-py` both ship capable synchronous
clients, and FastAPI runs sync route handlers in a threadpool, so a blocking
backend call does not stall the event loop. What async would actually buy is
higher concurrency per process — real, but a separable decision that can be
taken later without redoing this work. The cost of the choice is that a future
high-throughput deployment pays threadpool overhead rather than getting true
async I/O.

## `search()` belongs to `StorageBackend`, not a separate index (2026-08-28)

`StorageBackend` exposes `search(vector) -> SearchHit | None` alongside the
key-value operations. The alternative, argued for in `future-work/storage.md`,
is a distinct `VectorIndex` abstraction so that durability and similarity search
stay separable — a Postgres-for-storage plus hnswlib-in-RAM combination is then
expressible. It was rejected here for two reasons. First, the Phase 2 plan names
only `StorageBackend`, and inventing a second abstraction nobody asked for is
exactly the speculative structure this project avoids. Second, and decisively, a
backend that could only be *iterated* would force every similarity comparison
into Python, which is precisely what the planned pgvector backend exists to
avoid — that backend's entire value is pushing the nearest-neighbour query into
SQL against an HNSW index. Adding `search` to the protocol later would be a
breaking change to every implementation, so it goes in from the start.

## The backend returns the nearest entry; `Cache` applies the threshold (2026-08-28)

`search()` takes only a vector and returns the single nearest entry with its
score, regardless of whether that score clears the similarity threshold. Pushing
the threshold into the backend looks tempting — a SQL backend could filter in
the query and return less data — but it would discard information the project
already depends on: `LookupResult` reports the best similarity *even on a miss*,
which is what lets a caller see how close the nearest entry was, and what the
benchmark's threshold sweep post-processes. Keeping the cutoff in `Cache` also
keeps all matching policy in one place. Nothing is lost on the SQL side, since
`ORDER BY embedding <=> query LIMIT 1` returns the nearest row regardless of any
threshold anyway.

## Eviction policy stays in `Cache`; the backend supplies the mechanism (2026-08-28)

The backend exposes `touch(key)`, `evict_oldest()` and `__len__`, but the
decision of *when* to evict — only after a genuinely new key pushed the store
past `max_size` — remains in `Cache.put`. Moving the whole policy into the
backend is attractive because real stores have their own eviction (Redis has
`maxmemory-policy allkeys-lru`; Postgres would need an `ORDER BY last_used_at`
query), and it would let each backend use its native mechanism. It was rejected
for this increment because the policy carries a subtlety that is easy to lose in
translation: a *semantic* hit refreshes the recency of the entry that matched,
which is not the key that was looked up. That is why `touch()` is a separate
protocol method rather than a side effect of `get()` — the two take different
keys. Revisit if a backend's native eviction turns out to be materially cheaper.

## `InMemoryBackend` is deliberately mapping-like (2026-08-28)

`__contains__`, `__getitem__`, `__len__` and `clear()` are part of the
`StorageBackend` protocol rather than implementation details of the in-memory
version. The immediate reason is empirical: 19 assertions across the existing
test suite read `cache._store` as a mapping (`"a" not in cache._store`,
`restored._store["a"].embedding`, `cache._store.clear()`), and the increment's
acceptance criterion was that no test file change. The broader justification is
that a keyed store genuinely is a mapping, and these operations are cheap to
provide in any backend — `__contains__` is a `SELECT 1`, `__len__` a `COUNT`.
The honest caveat is that `__len__` is O(1) in memory and a table scan or an
estimate in SQL, so a future backend may want `Cache` to stop calling it on
every `put`; noted rather than pre-solved.

## `CacheEntry` moved from `app/cache.py` to `app/storage.py` (2026-08-28)

The entry dataclass now lives with the storage layer, since it is the unit the
storage layer stores rather than something the matching logic owns — and
`StorageBackend` cannot reference it without either living in the same module or
importing from `app.cache`, which would invert the dependency. `app/cache.py`
re-exports it via `__all__` so `from app.cache import CacheEntry` keeps working
for any caller written against the old location.

## Storage tests are a conformance suite, not implementation tests (2026-08-28)

`tests/test_storage.py` runs every assertion through a `backend` fixture
parameterised over a `BACKENDS` list, which currently holds only
`InMemoryBackend`. Parameterising over a one-element list is mild speculation —
the alternative is straightforward tests naming the class directly, with
increment 11 generalising them when a second backend actually exists. It was
taken anyway because the Phase 2 plan calls this the *reference* implementation
and increment 15 will document it as the pattern a contributor follows: what
makes that meaningful is a suite that defines the contract rather than one
implementation's behaviour, and the difference is three lines of fixture. The
tests use hand-made orthonormal vectors rather than the real embedding model,
since the contract concerns ordering and retrieval, and orthonormal inputs give
exact expected similarities instead of approximate ones.

## `cosine_similarity` lives in its own module, not with the embedder (2026-08-28)

The comparison function sits in `app/similarity.py` rather than
`app/embeddings.py`, where it began. Grouping it with the embedder looked
natural — both concern vectors — but `app/embeddings.py` imports
`sentence_transformers` at module level, so any caller wanting only three lines
of numpy paid an ~11.3 s import for the whole ML stack. That cost was invisible
until increment 9's storage layer became the first module needing the arithmetic
without the model: `import app.storage` measured 11.5 s and the storage
conformance suite took 16 s to test a dictionary. After the split those are
220 ms and 0.18 s, with `torch` never imported. The alternative of putting the
function directly in `app/storage.py` was rejected because similarity is not a
storage concept and a future non-storage caller would then import the storage
layer to get it. `app/embeddings.py` re-exports the name so existing imports
keep working — a two-line compatibility shim rather than a breaking change.

## Recency is a Postgres sequence, not a timestamp (2026-08-28)

`PostgresBackend` tracks LRU order with a `recency bigint` column fed by a
dedicated sequence, assigned via `nextval()` on both insert and `touch`. The
natural design is `last_used_at timestamptz DEFAULT now()`, and it is subtly
broken: `now()` returns *transaction* start time, so multiple writes inside one
transaction receive identical values, and even across transactions the clock
resolution can produce ties. Ordering is then ambiguous and LRU eviction picks
arbitrarily among tied rows — which the conformance suite would surface as
intermittent failures rather than a clean one. `clock_timestamp()` narrows the
window without closing it. A sequence is strictly monotonic regardless of clock
or transaction boundaries. `bigserial` was rejected because it advances only on
insert, and `touch()` must bump an existing row. The cost is one extra database
object to create and drop alongside the table.

## `search()` orders by distance *then* recency (2026-08-28)

The query is `ORDER BY embedding <=> %s, recency LIMIT 1` rather than ordering by
distance alone. Increment 10 pinned the contract that ties go to the older
entry — a rule that fell out of `InMemoryBackend`'s strict `>` comparison over
oldest-first iteration. SQL makes no such promise: with equal distances the
planner may return any of the tied rows, and could return a different one
between runs. Adding `recency` as a secondary sort makes the SQL backend match
the contract exactly. This is the concrete instance of the risk noted when that
test was written — that a SQL backend would get tie-breaking wrong for free —
and it is the clearest argument for having written the conformance suite before
the second implementation rather than after.

## HNSW rather than IVFFlat (2026-08-28)

The Phase 2 plan names "HNSW/IVFFlat indexing"; only HNSW is implemented.
IVFFlat partitions the vector space by k-means and must be *trained* on rows
that already exist, so creating it on an empty cache produces a poor index that
stays poor until explicitly rebuilt — and a cache starts empty by definition and
churns constantly through eviction, so there is no stable distribution to train
against. HNSW requires no training and handles incremental inserts, which is
what this workload actually does. IVFFlat's advantage is lower memory at very
large scale, which is not a constraint this project has. The honest cost of
either choice is that both are *approximate*: at scale `search()` may not return
the true nearest neighbour, a real behavioural divergence from
`InMemoryBackend`. Postgres falls back to a sequential scan on small tables, so
the conformance tests get exact results and cannot detect this — the divergence
only appears at a scale no test currently reaches.

## `PostgresBackend` lives in its own module (2026-08-28)

`PostgresBackend` is in `app/postgres.py`, not alongside `InMemoryBackend` in
`app/storage.py`, even though they implement the same protocol and grouping them
would be the obvious organisation. `app/storage.py` is imported by `app/cache.py`
on every run, and was just cut to a ~200 ms import by moving `cosine_similarity`
out of the `sentence_transformers` dependency chain; adding `psycopg` to it would
undo that for every process that never touches Postgres. This is the same
principle as the `app/similarity.py` split, applied before it became a problem
rather than after: module boundaries should follow the dependency graph, not the
subject matter. Verified rather than assumed — `import app.storage` remains
182 ms and does not load `psycopg`.

## Postgres tests skip rather than fail without a database (2026-08-28)

The conformance suite reads `SEMCACHE_TEST_POSTGRES_DSN` and calls
`pytest.skip()` when it is unset, so the full suite passes on a machine with no
Postgres (79 passed, 25 skipped) and exercises both backends when one is
configured (104 passed). The alternative — failing when the database is absent —
would make a clean checkout look broken to anyone reading the project, and would
break increment 14's CI unless a database service were wired in from the start.
The risk of skipping is that a silent skip reads like a pass; pytest reports the
skip count and reason explicitly, which is enough for now, though CI should
eventually assert that the Postgres tests actually ran rather than trusting the
total.

## Configuration via pydantic-settings and env vars, not a YAML file (2026-08-28)

The Phase 2 item says "environment variables / a config file". Implemented as
`SEMCACHE_*` environment variables plus an optional `.env`, read by
`pydantic-settings`. YAML was considered and rejected: it needs PyYAML plus a
file-discovery story (where does the file live, what overrides what), and
increment 13 is docker-compose, where environment variables are the natural
interface anyway. A `.env` file satisfies "a config file" while costing nothing
extra, since pydantic-settings reads it natively. `pydantic-settings` over
hand-rolled `os.environ` parsing because the project already speaks pydantic,
and type coercion plus validation with clear startup errors is most of the value
— a bad threshold now fails at boot with a readable message rather than on the
first request.

## Module constants remain as library defaults (2026-08-28)

`SIMILARITY_THRESHOLD`, `DEFAULT_MAX_SIZE` and friends still exist in their own
modules after this increment, which a strict reading of "no more hardcoded
constants" would forbid. They are kept because `Cache()` is constructed directly
by roughly thirty tests, the benchmark and the demo, and a library class needs a
sane default when used without a configuration system; requiring every caller to
build a `Settings` first would be a large, disruptive change for no benefit at
those call sites. The `Settings` fields default to those same constants by
importing them, so there is a single source of truth rather than two copies free
to drift. The distinction being drawn is between a *library* default (what
`Cache()` does with no arguments) and a *deployment* default (what the service
runs with), and only the latter needed to become configurable.

## No cached `get_settings()` singleton (2026-08-28)

`Settings` is constructed where it is needed rather than returned from an
`lru_cache`-decorated accessor, which is the conventional FastAPI pattern. The
cache would freeze the environment at first call — the same failure mode
deliberately avoided in `app/llm.py`, where caching a provider would have made a
later `SEMCACHE_LLM_MODEL` change silently ineffective, breaking the 1b/3b demo
switch that motivated the configuration in the first place. Construction is
cheap, so the caching buys almost nothing. The cost is that a module reading
settings at import time (as `app/main.py` does) still captures them once per
process, which is correct for a service but means tests that need different
settings construct their own rather than mutating a global.

## Snapshotting defaults off for the Postgres backend (2026-08-28)

`effective_snapshot_path` returns the default JSON path when the backend is
in-memory and `None` when it is Postgres, with an explicit
`SEMCACHE_SNAPSHOT_PATH` overriding either way. Keeping snapshots unconditional
would be simpler and more predictable, but writing a JSON dump of an
already-durable database on every shutdown is pure waste, and worse than waste:
the snapshot silently caps the restorable cache at whatever fits in one file,
which quietly reintroduces the limit the database was adopted to remove. Making
the default depend on the backend means the right thing happens without
configuration, at the cost of one more conditional behaviour to know about.

## Optional dependencies are imported lazily; required ones are not (2026-08-28)

`build_backend` imports `PostgresBackend` inside its `postgres` branch, and
`app/config.py` mirrors two Postgres constants rather than importing them, so
that `psycopg` never loads in a process using the default backend. By contrast
`app/config.py` imports `app/cache.py` (and transitively
`sentence_transformers`) at module level without concern. The line is whether the
dependency is *required*: `sentence-transformers` is needed by any working
deployment, while `psycopg` is needed only by deployments choosing Postgres and
may not even be installed. The first draft of this module violated its own rule
with an innocuous `from app.postgres import DEFAULT_TABLE`, which imports
`psycopg` just as surely as importing the class would — import side effects do
not care why the module was imported. A test now asserts `psycopg` stays out of
`sys.modules` when a memory backend is built, which is a more reliable guard
than remembering the principle.

## CPU-only torch wheels in the image (2026-08-28)

The Dockerfile installs from `--extra-index-url
https://download.pytorch.org/whl/cpu`. A plain `pip install torch` resolves to
the CUDA build and pulls roughly 2 GB of `nvidia-*` libraries that a CPU-only
inference service never loads — measured here as the difference between a 2.34 GB
image and one nearer 4.5 GB. The cost is that this image cannot use a GPU; a
GPU deployment would need a separate build, which is the right trade when the
embedding model is a 22 M parameter MiniLM that runs fine on CPU. Verified rather
than assumed: `torch.cuda.is_available()` is False and the site-packages
directory contains zero `nvidia` packages.

## Model weights baked into the image, offline mode set afterwards (2026-08-28)

`SentenceTransformer('all-MiniLM-L6-v2')` runs at build time so the ~88 MB of
weights ship inside the image, and `HF_HUB_OFFLINE=1` is set at runtime so a
cache miss on those weights fails loudly instead of silently downloading. The
alternative — fetching at first use — keeps the image ~90 MB smaller but makes
every cold start slow, makes startup depend on huggingface.co being reachable,
and fails outright in an air-gapped network. The ordering matters and is easy to
get wrong: `HF_HUB_OFFLINE` must be set *after* the download step, because
`ENV` applies to subsequent build stages too. Declaring it in the opening `ENV`
block made the first build of this image fail, with the offline guard blocking
the very download that offline operation depends on.

## The database port is not published in compose (2026-08-28)

`docker-compose.yml` maps only the api's 8000; the `db` service exposes nothing
to the host. The api reaches it over the compose network as `db:5432`, so the
mapping would exist purely for human convenience — and on a typical development
machine the obvious ports are already taken, as they were here with a local
PostgreSQL on 5432 and the increment 11 test container on 5433. A published port
that collides makes `docker compose up` fail on someone else's machine for
reasons having nothing to do with this project. A commented-out `5434:5432`
mapping documents how to get access when it is wanted.

## `/stats` as the container healthcheck, with no liveness/readiness split (2026-08-28)

The api healthcheck fetches `/stats`, the cheapest endpoint that already exists,
with a 60-second `start_period` to cover embedding-model load. This deliberately
conflates liveness and readiness, which `future-work/deployment.md` argues at
length should be separate: a liveness probe must *not* check dependencies, or a
database outage turns into a fleet-wide crashloop, while a readiness probe
should check exactly those dependencies. Implementing that split means adding
`/health/live` and `/health/ready` endpoints, which is application work beyond
"bundle a compose stack". Recorded as a known simplification rather than left
implicit, because the current healthcheck would keep a pod in service that
cannot reach its database.

## Empty environment variables are treated as unset (2026-08-28)

`Settings` runs a `field_validator` turning empty or whitespace-only strings into
`None` for `snapshot_path` and `postgres_dsn`. Without it, `SEMCACHE_SNAPSHOT_PATH=`
parses to `Path("")`, which is `Path(".")` — a valid path pointing at the working
directory — so the service tries to load a snapshot from a directory and would
try to write one there on shutdown. This surfaced on the first `docker compose
up`, from a compose file that set the variable to `""` meaning "disabled".
Environment variables have no null value, so `VAR=` is the ordinary way to
express absence and should behave as absence. The alternative, requiring the
variable to be omitted entirely, is technically defensible and practically
hostile: compose files, CI systems and Kubernetes manifests all make setting a
variable to empty far easier than conditionally omitting it.

## Postgres tests fail under CI rather than skipping (2026-08-28)

`tests/test_storage.py` skips its Postgres parameters when
`SEMCACHE_TEST_POSTGRES_DSN` is unset, except when `CI` is also set, where it
fails instead. The skip exists so that a fresh checkout passes without a
database — someone reading the project should not need Postgres running to see
the tests go green. In CI that same behaviour is a trap: a service container
that failed to start would leave the run green with a quarter of the storage
coverage silently missing, and a passing build is exactly when nobody reads the
output closely. Making the environment decide keeps both properties. GitHub
Actions sets `CI=true` on its own, so this required no new configuration. The
generalisation worth remembering: a skipped test is an unverified claim about
the environment, and where the environment is controlled, that claim should be
checked.

## CI runs tests only — no image build, no linting (2026-08-28)

The workflow installs dependencies and runs pytest. Building the Docker image
was considered and left out: it takes about seven minutes, it verifies packaging
rather than correctness, and it belongs in a separate job gated differently
(probably on merges to `main`, not on every push to a branch). Linting was left
out for a different reason — adding ruff now would mean fixing whatever it flags
across twelve modules in the same change, which is a code-style decision wearing
a CI costume. Both are small additions later; neither is what "run the full
pytest suite on every PR" asked for.

## CI installs CPU-only torch wheels (2026-08-28)

The install step passes `--extra-index-url https://download.pytorch.org/whl/cpu`,
mirroring the Dockerfile. Without it, a cache miss makes every runner download
the CUDA build — roughly 2 GB of libraries no CI job will ever use — which is
slow and, on a busy repository, wasteful of the shared runner pool. The cost is
that CI cannot exercise GPU code paths, which this project does not have.

## CONTRIBUTING.md documents this project, not open source in general (2026-08-28)

The file covers setup, the test commands, and the three extension points, and
deliberately omits a code of conduct, PR templates, commit-message conventions
and contributor-etiquette prose. Those are conventional and would make the file
look more complete, which is precisely the problem: they carry no information
specific to this project, and padding the document makes the parts that do carry
information — the four contract divergences the Postgres backend actually hit,
the silent failure mode of mixing embedding models, the lazy-import rule for
optional dependencies — harder to find. If the project ever takes outside
contributions at volume, that boilerplate is worth adding then, when it is
answering real questions rather than anticipating imagined ones.

## `LLMProvider` documented alongside the other two protocols (2026-08-28)

The Phase 2 item names `StorageBackend` and `EmbeddingProvider`.
`CONTRIBUTING.md` documents `LLMProvider` too. It is the same protocol shape,
it is the extension a reader is most likely to want next (adding OpenAI or
Anthropic), and a contributing guide that explains two of three interfaces
invites the reasonable inference that the third is different or private. The
section is short and mostly conventions — env-var precedence, raising `LLMError`
rather than a provider-specific exception, accepting an injectable client for
tests, not adding a singleton.

## `OpenAIProvider` uses `httpx`, not the `openai` SDK (2026-08-29)

The OpenAI provider builds its request with `httpx`, which the project
already depends on for `OllamaProvider`, rather than adding the official
SDK. The SDK gives automatic retries, streaming, typed exceptions,
async support and pagination; this provider makes one POST with a bearer
token and needs none of it. The trade is a seventh direct dependency
against roughly forty lines of request-building and error translation.
Rejected because the dependency is permanent and the forty lines are
written once — and because the error messages this file produces are
better than the SDK's for this use: 401 and 429 both get a message
saying which of their two common causes applies, which is what a reader
whose script just stopped needs to know. Revisit if streaming or tool
calls are ever wanted, since those are where the SDK earns its place.

## The OpenAI API key is read at call time (2026-08-29)

`OpenAIProvider` reads `OPENAI_API_KEY` inside `call()` rather than in
`__init__`, so constructing a provider without a key is not an error and
a key exported afterwards still works. The alternative — validating in
the constructor — fails earlier, which is usually better, but here it
would make `OpenAIProvider()` unusable as a default argument and would
put the failure a step away from the place where the message ("set
OPENAI_API_KEY, or pass api_key=...") can be acted on. The cost is that a
missing key surfaces one call later than it could.

## A null completion raises rather than caching an empty string (2026-08-29)

`_extract_text` raises `LLMError` when `choices[0].message.content` is
null, which is how OpenAI signals a refusal or a tool call. The
alternative is to cache whatever came back. This is the one place where
the cache can actively make things worse rather than merely failing to
help: an empty string stored under a prompt is served again for every
later paraphrase of that prompt, so a single refusal becomes a permanent
wrong answer for a whole cluster of questions. Raising costs an
uncached miss; caching costs a poisoned entry.

## `examples/postgres_demo.py` exists to show persistence across processes (2026-08-29)

The third example script exists because `live_demo.py` demonstrates a
cache hit *within one process*, which the in-memory backend does
perfectly well — so nothing in the repository actually showed what the
Postgres backend is for. `postgres_demo.py` is run twice: the first run
populates the table and calls the model, the second run answers both
prompts from rows a previous process wrote, making zero model calls. The
alternative was a third script demirroring the other two against a
different provider, which would have made `examples/` look complete while
demonstrating one capability three times.
