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
neither mode.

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

## 2026-08-27 — Increment 5: persistence (JSON snapshot on shutdown/reload)

**What:** `Cache.save_snapshot(path)` and `Cache.load_snapshot(path)` write and
read the store as JSON, wired into FastAPI's `lifespan` in `app/main.py` — load
on startup, save on shutdown. `Embedder` gained a `name` attribute so a snapshot
can record which model produced its vectors. New `tests/test_persistence.py`
(15 tests) covering the round trip and every rejection path.

**Why entries are a list, not an object keyed by prompt:** LRU recency *is* the
store's ordering, so it has to survive the round trip or reloading silently
scrambles which entry gets evicted next. CPython dicts preserve insertion order
and `json` round-trips that in practice — but the JSON spec says object keys are
unordered, so relying on it would make correctness depend on an implementation
detail of the interpreter. A list of entries, oldest first, makes the guarantee
explicit. There's a test that reloads and then puts past capacity, asserting the
pre-snapshot oldest entry is the one evicted.

**Why embeddings are stored rather than recomputed on load:** recomputing means
one `encode()` call per entry, and increment 4 measured that at ~23 ms — a full
1000-entry cache would take ~23 seconds to start, which is worse than just
starting cold. Storing them turns startup into a JSON parse. The cost is file
size: a 384-dim vector as JSON floats is ~8.5 KB against 1.5 KB raw, so a full
cache is about **8.6 MB** (measured, not estimated). Base64 would cut that ~4x
but makes the file unreadable, and readability is worth more than 6 MB here.

**Why counters aren't persisted:** restoring `hits`/`misses`/`latency` would
blend measurements across process boundaries and, worse, across code versions —
an increment-4 latency mean averaged with an increment-6 one describes neither.
That's the same failure the increment 4 entry describes, so it would have been
odd to build it in deliberately. After a reload,
`size: 1000, hits: 0` is an honest state.

**What I learned:**

*The dtype trap.* `np.ndarray.tolist()` on a float32 array produces Python
floats, which are float64. Load it back with a plain `np.array(...)` and you get
float64 vectors — so the cache would silently end up holding float32 vectors for
anything embedded this run and float64 for anything restored, at double the
memory, with similarity scores differing in the last decimals depending on which
side of a restart an entry came from. Nothing errors. Pinning
`dtype=np.float32` on load fixes it, and there's a test asserting the dtype
specifically, because this is exactly the kind of thing that silently regresses.

*Verifying the round trip properly.* Asserting the restored bytes match is
necessary but not sufficient — what actually matters is whether a restored
vector still *behaves* like an embedding. Reloading and then looking up a
paraphrase gives a 0.9567 semantic hit, which is the real proof.

*`TestClient` and lifespan.* Lifespan handlers only run when `TestClient` is
used as a context manager (`with TestClient(app) as c:`). The existing tests use
a module-level `client = TestClient(app)`, so they never trigger it — which is
lucky, because otherwise every test run would have been loading and writing
snapshot files into the repo as a side effect. The one test that does exercise
lifespan opts in explicitly and monkeypatches the path to `tmp_path`.

*Atomicity is two lines.* Writing to `path.tmp` and calling `os.replace()`
(atomic on Windows and POSIX both) means a process killed mid-write leaves the
previous snapshot intact instead of a truncated file that fails to parse
forever after. Worth noting the limitation this doesn't solve: the shutdown hook
only runs on a *graceful* stop, so a SIGKILL still loses everything since
startup. That gap is what write-ahead logging exists for —
`future-work/storage.md` covers it.

**One thing I added beyond the agreed plan:** `load_snapshot` trims to
`max_size`. Without it, loading a snapshot written under a larger capacity
leaves the cache permanently over its own limit — `put()` evicts only one entry
per new key, so a 2000-entry snapshot in a 1000-entry cache would take 1000
writes to come back into range. That's an invariant violation rather than a
feature, which is why I didn't leave it for later.

## 2026-08-27 — Increment 6: real workload benchmark

**What:** `benchmarks/workload.py` (25 hand-written topic clusters, each with a
canonical prompt plus 3 real rewordings, and 42 one-off prompts) and
`benchmarks/run_benchmark.py` (runner, measurement, reporting). No new
dependencies. Runs in ~7 seconds.

**Headline result at the current 0.8 threshold, 500 requests, seed 42:**

```
exact hit   334  (66.8%)      hit rate      83.2%
semantic     82  (16.4%)      LLM calls     84 vs 500 baseline
miss         84  (16.8%)      avoided       416  (83.2% reduction)
```

**Why the paraphrases are hand-written:** template-generated variants ("What is
X?" → "What's X?") are trivially easy for the embedder, so measuring against
them would report on the template rather than the cache. The distinct prompts
also include deliberately adversarial near-misses — "center a div horizontally"
vs "vertically", "what year did WWI begin" vs "what year did WWII end" — because
that's where a semantic cache actually breaks. Both of those pairs duly showed
up as false positives, so the adversarial set earned its place.

**Six findings, in rough order of how much they surprised me:**

*1. A false positive is self-perpetuating.* This is the one I didn't see
coming. When "center a div vertically" wrongly matched the horizontal entry, it
was served the wrong answer — which means it was never stored. So the next time
that prompt appears, it matches wrongly again. **The wrong answer permanently
shadows the correct entry**, and the error repeats for as long as the prompt
keeps being asked. A false positive isn't a one-off mistake, it's a persistent
one, which makes precision matter considerably more than a per-request error
rate suggests.

*2. 0.70 strictly dominates 0.80, reproducibly.* The sweep at three seeds:

| seed | 0.70 | 0.80 |
| --- | --- | --- |
| 42 | 85.4% hit, 5 FP | 83.2% hit, 5 FP |
| 7 | 85.4% hit, 7 FP | 82.6% hit, 7 FP |
| 99 | 84.8% hit, 3 FP | 81.8% hit, 3 FP |

Identical false-positive counts, 2-3 points more hit rate. The cliff is between
0.65 and 0.70 (false positives roughly double below it). So 0.70 is the knee:
the lowest threshold that still holds precision. After five increments of
`decisions.md` describing 0.8 as "a guess," it finally has a measured
alternative.

*3. Lowering the threshold reduces exact hits.* Counterintuitive and obvious in
hindsight: at 0.50 the exact-hit count drops from 394 to 264. Aggressive
semantic matching means fewer entries are ever *stored*, because a prompt that
gets served from a neighbour never gets a `put()`. So exact-repeat traffic loses
the fast path it would otherwise have had — and those lookups now cost ~18 ms of
embedding instead of ~0.003 ms. A loose threshold doesn't just cost accuracy, it
costs latency.

*4. The exact/semantic gap is enormous.* 0.003 ms vs 18.7 ms — about **6,000x**,
even wider than increment 4's 1,500x measurement, since the earlier figure came
from a single-entry cache and included first-call warmup. Two thirds of traffic
takes the microsecond path.

*5. Every miss embeds the prompt twice.* `lookup()` embeds to search, then
`put()` embeds the identical string again: 16.3 ms + 16.4 ms per miss, the
near-identical halves confirming it. Roughly half the miss overhead is
redundant. Not fixing it here — that's a change to `Cache`, not to a benchmark —
but it's the most obvious performance win available and worth a note before
increment 7.

*6. The cache makes misses slower, and the accounting has to admit it.* On a
miss you pay ~33 ms of cache work *before* the LLM call starts. Against an
assumed 800 ms call the trade is overwhelmingly worth it (82.2% wall-clock
saved), but the benchmark reports the overhead line explicitly rather than
quietly netting it off. The LLM latency is the only assumed number in the whole
report and is labelled as such.

**What I learned:** the sweep needed the same trace replayed a dozen times, and
re-embedding every prompt per replay would have dominated the runtime. Wrapping
the real embedder in a memoizing decorator and injecting it fixed that — which
was the first time increment 2's `Embedder` protocol actually paid for itself
outside a test. `decisions.md` justified that injection point on the grounds
that a swap should be "a new class, not a rewrite"; this was the new class, and
it took nine lines. Reassuring evidence ahead of the Phase 2 EmbeddingProvider
refactor.

Also: reporting a hit rate without a false-positive rate next to it is close to
meaningless, and the sweep table makes it visible in one glance — hit rate rises
monotonically as the threshold falls, all the way to 89% at 0.50 where precision
has collapsed to 90.8%. Any single number from that column, quoted alone, is a
number you can pick to suit the argument.

## 2026-08-27 — Increment 7: live LLM integration (Ollama)

**What:** `app/llm.py` — an `LLMProvider` protocol (`name` + `call(prompt) -> str`)
and one implementation, `OllamaProvider`, hitting
`http://localhost:11434/api/generate`. `examples/live_demo.py` sends a prompt,
takes a real cache miss and a real Ollama call, then sends a paraphrase and
serves it from cache with no LLM call, printing measured latency for both.
`tests/test_llm.py` adds 9 tests, none of which touch the network. No new
dependencies — `httpx` was already there for FastAPI's `TestClient`.

**Measured, both models, same script, no code changed between runs:**

| model | miss (LLM call) | hit (cache) | speedup |
| --- | --- | --- | --- |
| llama3.2:1b | 6,965.7 ms | 21.4 ms | **326x** |
| llama3.2:3b | 24,860.5 ms | 24.4 ms | **1021x** |

The 3b run was `SEMCACHE_LLM_MODEL=llama3.2:3b python examples/live_demo.py`.

**Verifying the prompt pair before choosing it — this was the useful part.**
The plan said to check the paraphrase actually clears 0.8 rather than assuming
it. Seven candidate pairs, scored against the real embedder:

```
0.9567  What is the capital of France? / What's the capital city of France?
0.9287  Why do we dream when we sleep? / What is the reason humans dream during sleep?
0.8629  Why is the sky blue? / What makes the sky appear blue during the day?
0.7749  How do vaccines work? / Can you explain the way vaccines protect the body?
0.7392  How does photosynthesis work? / Can you explain the process plants use to turn sunlight into energy?
0.7266  Explain how a refrigerator keeps food cold. / How does a fridge actually cool things down?
0.6825  How does photosynthesis work? / Explain how plants make food from sunlight.
```

**Three of seven failed**, including the photosynthesis pair I had listed
*first* in the plan as the likely pick. To a human those read as obvious
paraphrases. At 0.739 the cache would have missed, the demo would have made two
LLM calls, and the whole thing would have quietly demonstrated nothing. Had I
not measured, the natural next move would have been to blame the threshold and
lower it — which is exactly the trap the instruction to verify was guarding
against.

What separates the passes from the failures looks like *lexical* overlap more
than semantic distance: the winners share their key nouns ("dream"/"dream",
"sky"/"sky"), while the failures reword the central concept itself
("photosynthesis" -> "turn sunlight into energy"). That's a real limitation of
a 384-dimension MiniLM embedding, and a caution about how much genuine
paraphrase robustness the 0.8 threshold actually buys.

Picked "Why do we dream when we sleep?" at 0.9287 — good margin, and it
generates ~1,900 characters, which makes the 3b gap visible.

**Why no singleton, unlike `embeddings.py`:** that module caches its embedder
because loading 90 MB of model weights is expensive and must happen once.
Constructing an `OllamaProvider` allocates an `httpx.Client` and nothing else,
so a module-level cache would buy almost nothing while introducing a real
footgun — the first call would freeze the model name, and a later env-var change
would be silently ignored. Deliberately diverging from the neighbouring pattern
where the reason for the pattern doesn't apply.

**What I learned:** the miss path's `cache store` step measured 53 ms here
against ~16 ms in the benchmark, because `put()` embeds the *response* prompt
while the response itself is now ~1,900 characters of real LLM output rather
than a short synthetic string. Increment 6's double-embedding finding therefore
understates the cost slightly for realistic payloads — though against a 25-second
generation it's still noise.

Also: em-dashes in the demo's printed output got mangled when piped through
tools in a Windows shell. Swapped for ASCII. A demo is the one place where
"renders correctly everywhere" beats typography.

## 2026-08-27 — Increment 8: README + docs polish

**What:** Created `README.md` (there wasn't one). Fixed two structural problems
in `docs/architecture.md`: the `app/llm.py` section had been appended after the
`benchmarks/` entries instead of sitting with the other `app/` files, and all
four test modules were undocumented despite the rule in `CLAUDE.md` saying the
file covers *every* Python file in the project. Verified every relative link
across the docs resolves.

**Why the README leads with numbers rather than a description:** every cache
project claims a speedup. This one can show 326x and 1021x from a script anyone
can run, an 83.2% hit rate from a benchmark in the repo, and a 0.003 ms vs
18.7 ms path split. Those are the differentiator, so they go above the fold and
the prose comes after. Every figure in the README is one this repository
actually measured, quoted with its caveat.

**Why there's a "What this is not" section:** listing the limitations on the
front page of a portfolio piece feels counterintuitive, but a semantic cache
that doesn't state its false-positive rate is hiding the one thing that
distinguishes it from an exact-match cache. The section covers single-process
scope, the O(n) scan, the untuned threshold, snapshot-only durability, no auth,
and the self-perpetuating false-positive problem — each pointing at
`future-work/` for what fixing it would involve. Knowing where the edges are is
a stronger signal than pretending there aren't any.

**What I learned:** the link check found nothing broken across 141 links, which
was the least useful part of the exercise. The real finds came from mechanically
listing every Python file and diffing that against `architecture.md`'s
headings — which immediately surfaced four undocumented test modules and one
section filed in the wrong place. The docs had stayed *accurate* increment by
increment while quietly drifting *structurally*, because appending is the path
of least resistance and nothing ever re-reads the whole file. Worth repeating
that diff at the end of any future phase rather than trusting that per-increment
updates add up to a coherent document.

Also worth recording: writing the "What this is not" section was the first time
all the caveats scattered across five increments of `decisions.md` sat in one
place, and several of them turn out to be the same limitation viewed from
different angles — the untuned threshold, the self-authored benchmark corpus,
and the false-positive rate are one story about not having real traffic yet.

**Dropped, per instruction:** the `docs/concepts/` theory write-ups. The
directory was untracked from git (files kept on disk) and the requirement
removed from `CLAUDE.md`, so `build-log.md`, `decisions.md` and
`architecture.md` are now the whole documentation set. The handful of
references pointing into `concepts/` were rewritten to carry the explanation
inline rather than link to a file that is no longer in the repository.

## 2026-08-28 — Increment 9 (Phase 2): StorageBackend + EmbeddingProvider

**What:** New `app/storage.py` holding a `StorageBackend` protocol, the
`CacheEntry` dataclass (moved out of `app/cache.py`), a `SearchHit` result type,
and `InMemoryBackend` as the reference implementation. `Cache` now holds a
`StorageBackend` rather than an `OrderedDict`, and takes a `backend=` argument
alongside the existing `embedder=`. `Embedder` renamed to `EmbeddingProvider`
across four files.

**Success criterion, met exactly:** 54 tests pass with **zero edits to any test
file** — `git status tests/` is empty. The benchmark is also bit-identical:
334 exact / 82 semantic / 84 miss, 83.2% hit rate, 5 false positives, and every
row of the threshold sweep matches the pre-refactor run. That is what makes this
a refactor rather than a rewrite, and it is checkable rather than asserted.

**The constraint I found by looking rather than assuming.** Before writing
anything I grepped the tests for what they actually touch, and found **19
assertions reaching into `cache._store` directly**:

```python
assert "a" not in cache._store          # __contains__
assert restored._store["a"].embedding   # __getitem__
cache._store.clear()                    # clear()
```

So `InMemoryBackend` could not be an opaque interface — it had to stay
mapping-like on `__contains__`, `__getitem__`, `__len__` and `clear()`, or the
increment fails its own acceptance criterion. Those dunders are now part of the
protocol, documented as deliberate rather than incidental. A keyed store
genuinely *is* a mapping, so this isn't a compromise, but it constrained the
interface before the first line was written and I would not have discovered it
by reasoning about the design.

**Resolving the three Phase-2 friction points flagged back in increment 8:**

*Sync vs async.* I had flagged this as the thing that might force a breaking
change, since network-backed stores usually want async. The resolution turned
out to be simpler than expected: **don't go async.** `psycopg` and `redis-py`
both ship capable sync clients, and FastAPI already runs sync route handlers in
a threadpool, so a blocking backend call doesn't stall the event loop. Async
would buy more concurrency per process and would break every existing test
signature. Staying synchronous is a real commitment, not a dodge — and it's
separable, so it can be revisited without redoing this work.

*LRU policy.* `Cache` keeps deciding *when* to evict; the backend only provides
the mechanism (`touch`, `evict_oldest`, `__len__`). Moving the policy wholesale
into the backend would have risked losing increment 3's subtlety — that a
semantic hit refreshes the recency of the *matched* key, not the one looked up.
That's also why `touch()` is a separate protocol method from `get()`.

*Storage vs search.* `search()` is part of `StorageBackend`. A backend that
could only be iterated would force every comparison into Python, which is
precisely what increment 11's pgvector backend exists to avoid — the whole point
there is `ORDER BY embedding <=> query LIMIT 1` against an HNSW index. Adding
search later would have been a breaking interface change. Note this diverges
from `future-work/storage.md`, which argued for a separate `VectorIndex`; the
Phase 2 plan names only `StorageBackend`, so search lives there.

**One refinement to the agreed plan.** I had sketched
`search(vector, threshold)`. It became `search(vector) -> SearchHit | None`,
returning the nearest entry regardless of threshold, with `Cache` applying the
cutoff. The reason is a behaviour the project already relies on: `LookupResult`
reports the best similarity *even on a miss*, so a backend that filtered
internally would discard the number needed to say how close the nearest entry
was. A pgvector `ORDER BY ... LIMIT 1` returns the nearest regardless too, so
nothing is lost.

**A subtle ordering that had to be preserved.** The natural refactor is
"embed the prompt, then search." The original code checks `if not self._store`
*before* embedding, so a lookup against an empty cache costs microseconds rather
than ~18 ms. Reordering would have quietly added an embedding call to every
empty-cache miss — no test would have failed, and the live demo's first request
would have silently gotten slower. Kept the check where it was, with a comment
saying why.

**What I learned:** the parts of this that were hard were not the parts I
expected. Designing the protocol took minutes; the work was in finding what
*already depended* on the thing being replaced. Increment 2's decision to make
the embedder injectable also paid off again — the `EmbeddingProvider` half of
this increment was essentially a rename, because the interface had existed since
then. Half of increment 9 was done two months early by a decision made for a
different reason.

## 2026-08-28 — Increment 10 (Phase 2): InMemoryBackend as reference implementation

**What was already done:** the implementation. `InMemoryBackend` wrapping an
`OrderedDict` shipped in increment 9, because extracting the interface and
writing the first implementation of it is the same act. Writing new production
code to fill this increment would have meant inventing work.

**What was actually missing:** anything testing it. No test file referenced
`InMemoryBackend`, `StorageBackend` or `SearchHit` at all — the backend was
exercised only indirectly through `Cache`, and there was nothing stating what a
`StorageBackend` must *do*. That matters now, because increment 11 adds a second
implementation and increment 15 documents this one as "the pattern to follow."

**What I built:** `tests/test_storage.py`, 25 conformance tests written against
the protocol rather than the class. Every test goes through a `backend` fixture
parameterised over a `BACKENDS` list holding one entry today, so the Postgres
backend can be added to that list and validated against exactly these
expectations without the tests changing. Total suite is now 79.

Vectors are hand-made orthonormal ones, not real embeddings: the storage
contract is about ordering and retrieval, so orthonormal vectors give *exact*
expected similarities (1.0 and 0.0) rather than approximate ones, and there is
no reason for these tests to depend on a model.

**Two behaviours pinned down that were previously accidental:**

*`touch()` on an unknown key raises `KeyError`.* `Cache` only ever touches keys
it has just found, so the case shouldn't arise — but "shouldn't arise" was
undefined rather than decided. Defining it as an error rather than a silent
no-op means a caller that loses track of that invariant finds out immediately.

*`search()` breaks ties in favour of the older entry.* The comparison is a
strict `>` and iteration is oldest-first, so the first candidate encountered
wins. That was a consequence of how the loop was written, not a stated rule —
and it is exactly the sort of thing a SQL backend would get wrong for free,
since `ORDER BY embedding <=> query LIMIT 1` makes no promise about ties. Now
it's a test.

**All 25 passed first time**, which is the expected outcome given increment 9's
benchmark came out bit-identical. No bugs found.

**What I learned — a real finding, measured rather than assumed.** I predicted
this suite would run "in well under a second" since it touches no model. It took
16. Profiling the import chain explains it:

```
11497 ms  app.storage
11278 ms    app.embeddings
11277 ms      sentence_transformers
 7292 ms        sentence_transformers.backend
```

`app/storage.py` needs exactly one function from `app/embeddings.py` —
`cosine_similarity`, three lines of pure numpy — and pays an **11.3-second
`sentence_transformers` import** to get it, because that module imports
`SentenceTransformer` at module level. The storage layer has no business
depending on the embedding *implementation*, only on the arithmetic.

Left unfixed: moving `cosine_similarity` is a change to `app/embeddings.py`'s
public surface, which is beyond "implement InMemoryBackend." Flagged for a
decision instead. It matters more than it looks, because increment 15 will tell
contributors to run the conformance suite, and 11 seconds of torch import to
test a dict is a poor first impression of the extension path.

## 2026-08-28 — Fix: extract `cosine_similarity` into `app/similarity.py`

Not an increment — a scoped fix for the import-cost problem measured at the end
of increment 10.

**What:** `cosine_similarity` moved from `app/embeddings.py` to a new
`app/similarity.py`. `app/storage.py` now imports it from there;
`app/embeddings.py` re-exports it so `from app.embeddings import
cosine_similarity` keeps resolving.

**Measured before and after:**

| | before | after |
| --- | --- | --- |
| `import app.storage` | 11,497 ms | **220 ms** |
| `tests/test_storage.py` | 16.07 s | **0.18 s** |
| `torch` imported by `app.storage` | yes | **no** |

A 52x drop in import cost and 89x in suite runtime, for moving three lines of
numpy into their own file. The cause was that `app/embeddings.py` imports
`sentence_transformers` at module level (~11.3 s), so anything needing only the
arithmetic dragged in the entire ML stack. `sentence_transformers` and `torch`
are now not imported at all when the storage layer is.

79 tests still pass, and the old import path still resolves to the same function
object.

**What I learned:** the module boundary was drawn around a *topic* — "vectors" —
rather than around a dependency. `cosine_similarity` and
`SentenceTransformerEmbedder` are both about vectors, so grouping them looked
right, and the cost stayed invisible for seven increments because nothing
imported `app.embeddings` without also wanting the model. Increment 9's storage
layer was the first caller that needed one without the other, and it paid 11
seconds for the privilege. Worth remembering: what makes a module boundary good
isn't only cohesion of subject matter, it's whether importing one part forces you
to pay for the rest.

## 2026-08-28 — Increment 11 (Phase 2): Postgres + pgvector backend

**What:** `app/postgres.py` with `PostgresBackend`, a second `StorageBackend`
implementation storing entries in a Postgres table with an HNSW index over the
vectors. Added to the conformance suite's `BACKENDS` list, so it is validated
against the *same 25 tests* as `InMemoryBackend`. New dependencies:
`psycopg[binary]` and `pgvector`.

**Verified against a real database**, not in principle. There was no pgvector
anywhere — not pulled as an image, and not in the stock `postgres:16` image
already on the machine (checked
`/usr/share/postgresql/16/extension/`). Pulled `pgvector/pgvector:pg16` and ran
it on host port **5433**, since the local PostgreSQL 18.4 already owns 5432.
pgvector 0.8.6 on PostgreSQL 16.15.

**Results:**

```
conformance suite   50 passed   (25 tests x 2 backends)
full suite          104 passed with a DSN configured
                     79 passed, 25 skipped without one
```

End-to-end through `Cache` with real 384-dimension embeddings: the paraphrase
"What's the capital city of France?" scored **0.9567** against the stored "What
is the capital of France?" — *byte-identical to the in-memory backend's score
for the same pair*. pgvector's `<=>` cosine distance and the hand-written numpy
`cosine_similarity` agree exactly. LRU eviction also behaves correctly across a
real database, including an entry surviving because a semantic hit refreshed it.

**The two divergences I predicted in the plan both turned out to be real, and
both needed explicit handling:**

*Recency cannot be a timestamp.* The obvious `last_used_at timestamptz DEFAULT
now()` is wrong, because `now()` returns *transaction* start time — several
writes in one transaction get identical values, and clock resolution can tie
even across transactions. Ordering then becomes ambiguous and LRU picks
arbitrarily among ties. Used a dedicated Postgres **sequence** with `nextval()`
on both insert and `touch`, which is strictly monotonic regardless of clock or
transaction boundaries. `bigserial` would not work either: it only advances on
insert, and `touch()` has to bump an existing row.

*`search()` tie-breaking.* Increment 10 pinned that ties go to the older entry.
`ORDER BY embedding <=> %s LIMIT 1` promises nothing about ties — exactly the
case I flagged as one a SQL backend "would get wrong for free." Fixed with
`ORDER BY embedding <=> %s, recency`. That test was written before the backend
existed and would have caught the bug if I had not remembered; writing the
contract first is what made it cheap.

Also: `touch()` on a missing key had to check `cur.rowcount == 0` explicitly,
because an `UPDATE` matching nothing is perfectly legal SQL and would have
silently no-opped where the contract requires `KeyError`.

**The one thing that actually broke:** `pgvector` returns its own
`pgvector.vector.Vector` type from a `SELECT`, not a numpy array, so
`np.asarray()` raised `TypeError: float() argument must be a string or a real
number, not 'Vector'` — 13 tests failing identically. Rather than guessing at
the API I inspected the object, found `.to_numpy()`, and wrote a `_to_array()`
helper that handles both that and the bare arrays older versions returned. Worth
noting the failure was loud and uniform, which made it a two-minute fix; a
subtler adapter bug returning *wrong* numbers instead of the wrong type would
have been far more expensive.

**Why HNSW and not IVFFlat**, despite the plan item naming both: IVFFlat must be
trained on rows that already exist, so building it on an empty cache produces a
poor index that stays poor until rebuilt — a bad fit for a store that starts
empty and churns constantly. HNSW needs no training and handles incremental
inserts.

**What I learned.** `EXPLAIN` on the smoke test showed a **Seq Scan**, not an
index scan, on a three-row table — the planner correctly ignores HNSW until the
table is big enough to warrant it. That resolves a worry from the plan: HNSW is
approximate, so in principle it could return a non-nearest neighbour and diverge
from `InMemoryBackend`; at conformance-test scale Postgres falls back to an
exact scan, so the tests measure what they intend to. It also means the
approximation only appears at production scale, where no test currently reaches
— a real gap, documented rather than pretended away.

The other lesson repeats the `similarity.py` one: `PostgresBackend` lives in its
own module rather than in `app/storage.py`, because putting `psycopg` there
would make every process that never touches Postgres pay for the import.
Verified: `import app.storage` is still 182 ms and does not pull in `psycopg`.

## 2026-08-28 — Increment 12 (Phase 2): configuration

**What:** `app/config.py` with a `Settings` class (pydantic-settings, `SEMCACHE_`
prefix, `.env` support), a `build_cache()` factory, and a `describe()` helper for
startup logs. `app/main.py` now assembles its cache from configuration instead of
calling `Cache()` with no arguments. New `tests/test_config.py` (18 tests),
`.env.example`, and `pydantic-settings` in requirements.

**The gap this actually closed:** increment 11 built a Postgres backend that was
unreachable — `app/main.py` hardcoded `Cache()`, which always means
`InMemoryBackend`, so using Postgres required editing source. Now:

```
SEMCACHE_BACKEND=postgres SEMCACHE_POSTGRES_DSN=... uvicorn app.main:app
```

Verified end to end: the FastAPI app came up on `PostgresBackend` with threshold
0.75 and capacity 25 all from the environment, served a semantic hit at 0.9567,
and the row was confirmed present in the actual database table. No code edited.

**Results:** 97 passed / 25 skipped without a database, 122 passed with one. All
pre-existing tests still green — with no environment set, the defaults reproduce
the old behaviour exactly.

**Four decisions worth recording:**

*The module constants stayed.* A strict reading of "no more hardcoded constants"
would delete `SIMILARITY_THRESHOLD = 0.8` from `app/cache.py`. Kept, because
`Cache()` is constructed directly by ~30 tests, the benchmark and the demo, and a
library class needs a sane default when used without a config system. The
`Settings` fields *default to those same constants* by importing them, so there
is one source of truth rather than two copies that drift. The increment's intent
— configure a deployment without editing code — is met either way.

*No cached `get_settings()`.* The standard FastAPI pattern wraps settings in
`lru_cache`, which freezes the environment at first call. That is the identical
footgun deliberately avoided in `app/llm.py`, where caching a provider would have
made a later `SEMCACHE_LLM_MODEL` change silently ignored — and that change is
exactly how the 1b/3b demo switch works. `Settings()` is cheap; construct it
where needed.

*Snapshotting defaults off for Postgres.* Writing a JSON snapshot of a durable
database is wasted work, and worse, it would silently cap the cache at whatever
fits in one file. `effective_snapshot_path` returns the default path for the
memory backend and `None` for Postgres, with an explicit
`SEMCACHE_SNAPSHOT_PATH` overriding either way.

*Existing env var names were preserved by construction.* `SEMCACHE_LLM_MODEL`,
`SEMCACHE_LLM_HOST` and `SEMCACHE_POSTGRES_DSN` were already read directly by
`OllamaProvider` and `PostgresBackend`. With prefix `SEMCACHE_`, the fields
`llm_model` / `llm_host` / `postgres_dsn` resolve to those exact names, so
adopting `Settings` broke nothing and needed no migration. There is a test
asserting it.

**Two bugs I wrote and caught before running anything:**

The first draft of `config.py` had `from app.postgres import DEFAULT_DIMENSION,
DEFAULT_TABLE` at module level — which imports `psycopg` and completely defeats
the lazy import inside `build_backend` that exists three functions below it. The
fix draws a line I hadn't articulated before: **`sentence_transformers` is a hard
requirement so importing it eagerly is fine; `psycopg` is optional, and optional
dependencies get imported lazily.** The two constants are now mirrored in
`config.py` with a test asserting they match the real ones, so the duplication
can't drift.

The second: `get_default_embedder()` takes no arguments, so
`get_default_embedder(settings.embedding_model)` would have failed immediately.
`build_cache` now reuses the shared singleton when the configured model is the
default (so a test session doesn't reload weights) and constructs a fresh
embedder otherwise.

**What I learned:** writing the lazy import and then immediately undermining it
with an innocuous-looking `from app.postgres import <constant>` was a good
reminder that import side effects don't care *why* you imported a module. A
constant looks free; it isn't, if it lives in a module with a heavy import. The
regression test now asserts `psycopg` stays out of `sys.modules` for the memory
backend, which is a much more robust guard than remembering the rule.

## 2026-08-28 — Increment 13 (Phase 2): Docker Compose stack

**What:** `Dockerfile`, `.dockerignore`, and `docker-compose.yml` bundling the
cache service with a pgvector-enabled Postgres. `docker compose up` now gets a
working stack from nothing.

**Verified cold**, from a wiped volume: healthy in ~12 s, schema and HNSW index
created automatically on first connection, and a paraphrase served at 0.9287 —
matching the increment 7 measurement for that pair exactly.

```
docker compose down -v          # remove the volume entirely
docker compose up -d            # 12s to healthy
curl PUT /cache  -> {"stored":true}
curl POST /lookup -> {"hit":true,"match_type":"semantic","similarity":0.9287}
```

Configuration flows entirely through increment 12's `SEMCACHE_*` variables. No
application code was needed to make the Postgres path work in a container, which
is what those two increments were building toward.

**Measured, not guessed:**

| | |
| --- | --- |
| build time (cold) | 7m 15s |
| image size | **2.34 GB** |
| torch | 2.13.0**+cpu**, `cuda available: False`, **0** nvidia packages |
| baked model | 88 MB in `HF_HOME` |
| build context | ~1 MB (was 1.1 GB before `.dockerignore`) |

I predicted 1.5–2 GB and it came in at 2.34. The breakdown is almost entirely
irreducible library weight rather than build waste:

```
750 MB  torch          113 MB  transformers    109 MB  scipy
 74 MB  sympy           48 MB  sklearn          43 MB  numpy
```

Multi-stage would shave the pip metadata and little else, so the honest summary
is that a CPU-only sentence-transformers service is a ~2 GB image and the CPU
wheel index is what keeps it from being ~4.5 GB.

**Two bugs, both found only by actually running the thing.**

*I broke my own offline mode.* Setting `HF_HUB_OFFLINE=1` in the top `ENV` block
applies to build steps too, so the `RUN` that downloads the model — the step that
makes offline operation possible — was itself blocked from reaching
huggingface.co. The build failed with `We couldn't connect to
'https://huggingface.co'`. Moving the `ENV` to *after* the download fixed it.
Neat little ordering trap: the guard for runtime sabotaged the build that the
guard depends on.

*Empty environment variables are not null.* The compose file set
`SEMCACHE_SNAPSHOT_PATH: ""` intending "disabled". Pydantic parsed that into
`Path("")`, which is `Path(".")` — a real path — so the service tried to load a
snapshot from a directory:

```
Ignoring snapshot at .: [Errno 21] Is a directory: '.'
```

Increment 5's design held up here: `load_snapshot` logged and carried on rather
than crashing, exactly as intended for a regenerable cache. But the intent was
still wrong, and on shutdown it would have tried to *write* a snapshot onto a
directory. Fixed properly with a `field_validator` treating empty or
whitespace-only values as unset, plus three regression tests — because
environment variables have no null, and `VAR=` is the natural way to express
"off". **No unit test caught this**, because no test had ever passed an empty
string; a container did, on the first try.

**A third thing running it exposed:** the startup configuration summary added in
increment 12 was invisible. uvicorn configures its own loggers but leaves the
root logger without a handler, so application `INFO` records were dropped — the
`WARNING` above got through only because Python's last-resort handler starts at
WARNING. Added `logging.basicConfig` in `app/main.py`, which is a no-op if a
host application has already configured logging. The line a container operator
most wants to see first now actually appears:

```
INFO:  app.main - semantic cache starting: backend=postgres  threshold=0.8
       max_size=1000  model=all-MiniLM-L6-v2  snapshot=disabled
       dsn=postgresql://***@db:5432/semcache
```

**What I learned:** all three problems were invisible to 100 passing tests and
appeared within minutes of running the real artifact. Two were mistakes in
configuration I had written *in the same session* while explicitly reasoning
about that configuration. Tests verify the code you thought to write a test for;
running the thing verifies the composition. The `.dockerignore` number makes the
same point from the other direction — 1.1 GB of build context would have been a
silent tax on every build forever, and nothing but doing it would have shown it.

## 2026-08-28 — Increment 14 (Phase 2): GitHub Actions CI

**What:** `.github/workflows/ci.yml` running the full suite on every pull request
and on pushes to `main`/`develop`, with a `pgvector/pgvector:pg16` service
container so all **125** tests run rather than 100 with 25 skipped. Plus a
three-line change to `tests/test_storage.py` that turns the Postgres skip into a
failure under CI.

**The promise from increment 11, kept.** That increment's decision entry ended:
*"CI should eventually assert that the Postgres tests actually ran rather than
trusting the total."* This is that. A silent skip reads exactly like a pass, so
a service container that failed to start would have left the suite green with a
quarter of the storage coverage missing and nothing in the output saying so.
Now, when `CI` is set and no DSN is configured, the fixture calls `pytest.fail`
instead of `pytest.skip`. GitHub Actions sets `CI` automatically, so it needed no
new configuration. Verified both directions locally:

```
CI=true, no DSN    -> 25 passed, 25 errors   (loud, as intended)
CI=true, with DSN  -> 125 passed
```

**What I could and couldn't verify.** `act` isn't installed, so the workflow
itself is genuinely unverified until it runs on GitHub — saying otherwise would
be a guess. What I could do is verify the *substance*: run the exact sequence CI
performs inside a fresh `python:3.13-slim` container with nothing but
`pip install -r requirements.txt`, `CI=true`, and a DSN pointing at the compose
database over its network.

```
125 passed, 1 warning in 63.55s
```

That is the check worth having, because it catches the failure mode a local run
cannot: a dependency that only passes here because my virtualenv has something
extra installed. It also confirms torch CPU wheels exist for Python 3.13, which
I had flagged as a risk when choosing the version.

**Design notes:**

*CPU wheels in CI too.* The install step uses the same
`--extra-index-url .../whl/cpu` as the Dockerfile. Without it a runner downloads
the CUDA build — ~2 GB it will never use — on every cache miss.

*Two caches.* pip via `actions/setup-python`, and `~/.cache/huggingface` for the
~90 MB of model weights. Without the second, every run re-downloads the model
and CI depends on huggingface.co being reachable.

*`concurrency` with `cancel-in-progress`.* Superseding runs get cancelled, which
matters more than usual when installing torch dominates the run time.

*A `python -m app.config` step* before the tests, so a CI log opens with the
resolved configuration. Cheap, and it fails fast on a malformed environment
rather than surfacing as a confusing test error.

**Deliberately not included:** the Docker image build (7 minutes, a different job
with a different purpose) and linting (introducing ruff now would mean fixing
whatever it flags across twelve modules — a separate decision, not a CI one).

**What I learned:** the interesting part of this increment was not the YAML, it
was noticing that the skip-when-absent design from increment 11 becomes a
liability the moment CI exists. The same behaviour that makes a checkout
friendly to someone without a database makes CI dishonest, and the fix is to let
the *environment* decide which of those two contexts you're in. Worth
generalising: a test that skips is making a claim about the environment, and
when the environment is supposed to be controlled, that claim should be checked
rather than trusted.

**Still outstanding:** `requirements.txt` is unpinned, which CI sharpens — a new
torch or transformers release can turn the suite red with no change from me, and
yesterday's green build won't reproduce. Flagged rather than folded in, since
pinning is a real decision about update discipline.

## 2026-08-28 — Increment 15 (Phase 2): CONTRIBUTING.md

**What:** `CONTRIBUTING.md` covering setup, running the tests three ways, and
how to add each of the three protocols — `StorageBackend`, `EmbeddingProvider`
and `LLMProvider`. The `LLMProvider` section is beyond the letter of the Phase 2
item, which names only the first two, but it's the same shape and the obvious
next question a contributor asks.

**Verified by following it.** A CONTRIBUTING.md that has never been executed is
a guess, so rather than re-reading it I did what it says: wrote a throwaway
`ScratchBackend` from the contract table alone — a plain `dict` plus an explicit
recency counter, deliberately *not* an `OrderedDict`, so it couldn't accidentally
inherit the reference implementation's behaviour — then followed the wiring steps
verbatim.

```
step 3 (one line into BACKENDS)   -> 50 passed, 25 skipped
step 4 (two edits in config.py)   -> Settings accepted backend='scratch'
                                      build_backend returned ScratchBackend
```

All 25 conformance tests passed against a backend written only from the
documented contract, which is the strongest evidence available that the contract
table is complete and the "one line" claim is accurate. Everything was reverted
afterwards; `git status` on `app/` and `tests/` confirms no residue.

**And it found a real gap.** `describe()` reported `snapshot=disabled` for the
new backend. `Settings.effective_snapshot_path` returns the JSON path only when
`backend == "memory"` and `None` otherwise — the intent was "Postgres is already
durable", but the check is written against the *name*, not against durability.
So any third backend silently gets persistence turned off, whether or not it is
volatile. Added to CONTRIBUTING as a documented gotcha rather than changed,
since altering the default would be a behaviour change outside this increment's
scope.

**What the document deliberately isn't:** there is no code of conduct, no PR
template, no commit-message convention, no "be respectful" section. Those are
filler here, and they would dilute the parts carrying real information — the
four divergences the Postgres backend actually hit, the silent-failure mode of
mixing embedding models, and the lazy-import rule for optional dependencies.

**What I learned:** writing this made clear how much of the extension story was
carried by increment 10's conformance suite rather than by any prose. "Add your
backend to `BACKENDS` and 25 tests validate it" is a *checkable* instruction;
without that, the same document would have been a list of things to be careful
about, and a contributor's only feedback would have been whether the app seemed
to work. The measurable difference between those two situations was one
`pytest.fixture(params=...)` written two increments earlier for a different
reason.

## 2026-08-29 — Increment 16 (Phase 2): examples/

**What:** `app/openai.py` (a second `LLMProvider`), `tests/test_openai.py`
(14 tests), and two new scripts — `examples/postgres_demo.py` and
`examples/openai_demo.py` — plus `examples/README.md`. `live_demo.py`
was left alone; it is referenced from three docs and renaming it for
naming symmetry is not worth breaking them.

**The three scripts each show something the others don't:**

| script | shows | verified |
| --- | --- | --- |
| `live_demo.py` | miss vs. hit against a real model | ✅ 326x / 1021x |
| `postgres_demo.py` | the cache outliving the process | ✅ measured below |
| `openai_demo.py` | a hosted API behind the cache | ❌ never run |

**`postgres_demo.py` is the one worth having.** `live_demo.py` shows a
hit within a single run, which the in-memory backend does perfectly
well. Nothing demonstrated the actual justification for increment 11's
database backend: that the cache survives the process that filled it.
Run twice, in separate processes:

```
run 1 (--reset)  entries: 0 already stored
                 prompt     MISS  3.6 ms  - calling the model
                 paraphrase HIT   45.2 ms  semantic, similarity 0.9287

run 2            entries: 1 already stored
                 prompt     HIT   7.4 ms   exact
                 paraphrase HIT   68.0 ms  semantic, similarity 0.9287
```

Run 2 makes **zero model calls** and answers both prompts from a row a
*previous process* wrote. That is the claim the database backend exists
to support, and until now nothing in the repository demonstrated it end
to end.

**`OpenAIProvider` is written with `httpx`, not the `openai` SDK.** The
SDK gives retries, streaming and typed errors; this provider uses none
of them. The request is one POST with a bearer token, and `httpx` is
already a dependency because `OllamaProvider` uses it. A seventh direct
dependency for one HTTP call is not a trade this project makes.

Two details worth the space they take:

- **The API key is read at call time, not stored at construction.** A key
  exported after the provider is built still works, and constructing a
  provider without a key is not itself an error — the failure belongs at
  the call, where the message can say what to do about it.
- **A null `content` raises rather than caching `""`.** A refusal or a
  tool call comes back with `content: null`. Caching an empty string
  under that prompt would poison the cache for every later paraphrase of
  it — the one failure mode where the cache actively makes things worse
  rather than merely failing to help.

**What is *not* verified, stated plainly:** `openai_demo.py` has never
been run. There is no API key on this machine. `tests/test_openai.py`
exercises the real request-building and error-handling code against
`httpx.MockTransport`, which catches a malformed body, a missing header,
a mishandled 401, a 429 whose reason is buried in the JSON, and a
response shape change. It cannot catch a wrong assumption about what the
live service actually returns. The script may not work first time; the
docstring, `examples/README.md` and this entry all say so rather than
implying it was tested. What *is* verified is that with no key it stops
with an actionable message and exit code 1 rather than a traceback.

**What I learned:** the increment as specified was "add examples", but
two of the three examples needed code that didn't exist — a provider,
and in `postgres_demo.py`'s case, a reason to exist at all. The useful
question turned out to be "what does each script show that the others
don't", and answering it is what produced the persistence demo. Three
scripts that all showed a hit and a miss would have been a complete-
looking `examples/` folder that demonstrated one thing three times.
