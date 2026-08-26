# Entry Lifecycle and Quality

> Part of [Future Work](README.md). Design only — none of this is implemented.

## Current state

An entry enters the cache through `Cache.put` and leaves it exactly one way:
LRU eviction when `len(self._store) > self.max_size`. There is no expiry, no
deletion endpoint, and no way to remove a single bad entry short of restarting
the process.

Matching is governed by `SIMILARITY_THRESHOLD = 0.8`, a module-level constant in
`app/cache.py`. `../decisions.md` is refreshingly honest about it: "a guess, not
a tuned value — chosen because it comfortably separates the paraphrase pairs and
unrelated pairs used in this increment's tests." It is overridable per instance
but static for the lifetime of that instance.

The gap underneath all of this: **the system has no idea whether any hit was
correct.** `hits` counts how often a cached response was returned, not how often
returning it was a good idea. A threshold set too low produces confident wrong
answers that register as successes in every metric the cache reports. Hit rate
alone is not a quality signal — it is a quality signal only when paired with a
false-positive rate that nothing currently measures.

## Production design

### Per-entry TTL

Add `expires_at: datetime | None` to `CacheEntry`, with two expiry mechanisms,
both needed:

- **Lazy expiry** — check `expires_at` at lookup and treat an expired entry as a
  miss. Cheap and correct for anything actually queried.
- **Active expiry** — a background sweeper deleting expired entries. Without it,
  entries that are never queried again sit forever, occupying memory, LRU
  slots, and — worse — index nodes ([indexing.md](indexing.md)). Redis runs both
  for exactly this reason; sampling a random subset of keys per tick, as Redis
  does, avoids a full scan.

**The interesting part is that a global TTL is wrong.** "What is the capital of
France" is valid for years. "What is the latest version of Python" is stale in
weeks. "What is our current on-call rotation" is stale in hours. One number
cannot serve all three: set it short and you throw away good entries and
collapse the hit rate; set it long and you serve stale answers confidently.

Ways to set it per entry, roughly in order of practicality:

1. **Caller-specified.** The client passes `ttl_seconds` per request (or an
   `x-cache-ttl` header in proxy mode, see [interfaces.md](interfaces.md)). The
   application knows its own domain; this should be the primary mechanism.
2. **Policy rules by namespace or tag.** Config-level defaults — "anything in
   the `docs` namespace expires in 24 hours." Covers most real cases without
   per-request work.
3. **Keyword heuristics.** Prompts containing *today*, *latest*, *current*,
   *now*, *this week*, or a recent year get a short TTL automatically. Crude,
   cheap, and catches a meaningful slice of obviously time-sensitive queries.
4. **Classifier-assigned.** An LLM tags volatility at write time. Accurate and
   fully automatic; costs an extra model call per write, which partly defeats
   the purpose. Viable as an async background pass over new entries rather than
   inline.

An **adaptive** refinement: extend TTL for entries with high hit counts and
shorten it for entries that have never been hit. This overlaps with LRU — both
are "keep what gets used" — but TTL expresses *correctness* over time while LRU
expresses *value* under memory pressure. They are different axes and both belong.

### Invalidation API

```
DELETE /v1/cache/entries/{entry_id}      # one entry, by ID
DELETE /v1/cache/entries?prompt=...      # by exact prompt
POST   /v1/cache/invalidate              # bulk, by tag / namespace / age / similarity
DELETE /v1/cache/namespaces/{ns}         # everything for a tenant or namespace
```

**Tag-based invalidation is the workhorse.** Entries carry tags at write time —
`{"doc:api-reference-v3", "model:claude-opus-4", "tenant:acme"}` — and
`POST /invalidate {"tags": ["doc:api-reference-v3"]}` drops everything derived
from a document that just changed. This is the RAG-adjacent case that comes up
constantly in practice, it maps cleanly onto an inverted index from tag to entry
IDs, and it is cheap. It should be the default mechanism.

**Semantic-region invalidation** — "invalidate everything within 0.85 of this
probe vector" — is the flashier capability and much less useful. It is a vector
search followed by bulk delete, so it is easy to implement, but choosing a
radius that catches what you meant without catching what you did not is guesswork,
and there is no dry run that makes it safe by default. Offer it with a mandatory
`dry_run` returning affected counts and samples, and expect tags to handle 90%
of real requests.

Invalidation must propagate everywhere the entry exists: the store, the vector
index (a tombstone, with its rebuild implications), every replica
([distributed.md](distributed.md)), and — for GDPR-style deletion — snapshots in
object storage and any prompt text in logs. That last mile is the part that gets
forgotten ([security.md](security.md)).

### Adaptive similarity threshold

The goal is to stop treating `0.8` as a constant and start treating it as a
**classification threshold** with a measurable precision/recall curve.

**Signals that a hit was wrong**, weakest to strongest:

- **Immediate re-ask.** The same client sends a near-identical prompt seconds
  after a cached response, often with `no-cache` set. A strong implicit negative
  and completely free to collect.
- **Explicit feedback.** `POST /v1/cache/feedback {"request_id": ..., "verdict":
  "wrong"}` — a thumbs-down surfaced by the calling application. Sparse but
  unambiguous, and the right thing to build the API for even if adoption is slow.
- **LLM-as-judge on sampled traffic.** For a small percentage of hits, also call
  the upstream model, then have a judge model compare the cached response
  against the fresh one for equivalence. This is the highest-quality signal
  because it is available for *any* hit, not only ones a user complained about —
  and it is the same machinery as shadow mode below.

**The tuning mechanism.** Record, for every hit, the similarity score and
whichever verdict signals arrive. That yields a labelled dataset of
`(score, was_correct)`. From it, compute precision as a function of threshold and
pick the lowest threshold whose precision meets a target — say 95%. That is a
principled answer to "what should the threshold be," and it replaces the current
guess with a measurement. The same data reveals whether the *ordering* is even
useful: if wrong hits are scattered uniformly across the score range, no
threshold will work and the problem is the embedding model
([embeddings.md](embeddings.md)), not the number.

**Per-segment thresholds beat a global one.** The right cutoff differs by
domain: factual FAQ lookups tolerate loose matching, while code generation and
anything numeric needs near-exact matching, because two prompts differing only
in a variable name or a number embed almost identically and require completely
different answers. Thresholds per tenant, per namespace, or per prompt cluster
capture this; a single global number cannot.

**Guardrails, because a naive feedback loop will misbehave:**

- Require a minimum sample count before any adjustment.
- Bound the step size and clamp to a configured floor and ceiling. An automated
  system should never be able to drive the threshold to 0.3.
- **Keep an exploration fraction.** Raising the threshold reduces hits, which
  reduces the number of hits you can collect feedback on, which starves the
  signal that would justify lowering it again — the loop ratchets one way and
  never recovers. Serving a small random fraction of below-threshold matches
  (epsilon-greedy, ~1-5%) keeps data flowing from the region near the boundary,
  which is precisely where the decision is being made.
- Version every threshold change with a timestamp and rationale, alert on
  changes, and support instant rollback. Treat it as a config deploy, not an
  invisible background process.
- Start in **recommend-only** mode: compute and report the suggested threshold,
  let a human apply it. Automate only after the recommendations have been
  boring for a while.

### Shadow mode

Run the full cache path — embed, search, score, decide — but **always** serve the
live LLM response, logging what the cache *would* have returned.

This yields, before anyone depends on the cache:

- **Measured hit rate** on real traffic, not estimated from a test set. This is
  precisely what increment 6 on the build plan is reaching for, and shadow mode
  is the production-grade version of it.
- **Measured hit quality**, by comparing the would-have-served response against
  the response actually generated: exact match, embedding similarity, or an
  LLM judge. This is the number that does not exist today.
- **The full score distribution**, which shows directly whether the threshold is
  in the right place — a large mass of correct matches sitting just below the
  cutoff means hits are being left on the table.

It is also the correct validation vehicle for anything that changes matching
behavior: an embedding model migration ([embeddings.md](embeddings.md)), an ANN
index swap ([indexing.md](indexing.md)), or a threshold change. In each case you
compare candidate against incumbent on identical live traffic.

The cost is real: shadow mode pays full LLM price for every request while
providing zero latency benefit. Mitigate by sampling 1-10% of traffic and
running for a bounded window — a few days is usually enough to characterize a
distribution.

**The rollout ladder:** shadow on sampled traffic → serve to internal or
low-stakes traffic → percentage rollout with a kill switch → default on, with
shadow retained on a small sample as a permanent quality monitor. That last step
matters: quality drifts as the prompt distribution changes, and a permanent 1%
shadow sample is a cheap regression detector.

## Why it matters

- **A semantic cache is the rare cache that can be wrong.** An exact-match cache
  returns either the right value or nothing. A semantic cache decides that two
  different questions are close enough, and that decision has a false-positive
  rate. Everything in this file exists because that rate is currently unmeasured
  and unmanaged.
- **Hit rate without a false-positive rate is a vanity metric.** Lowering the
  threshold always improves hit rate, and the cost-savings dashboard
  ([observability.md](observability.md)) will happily report the resulting
  savings while quality quietly degrades. The two numbers have to be reported
  together or the optimization pressure points the wrong way.
- **Without invalidation, a wrong entry is permanent** until it happens to be
  evicted. That is not an acceptable operational posture for anything
  user-facing.
- **Staleness is a correctness issue that LRU cannot see.** A frequently hit
  entry is protected from eviction precisely *because* it is popular — so the
  most-served entries are the ones most likely to go stale unnoticed. TTL is the
  only mechanism that addresses this.

## Tradeoffs

| Decision | In favor | Against |
| --- | --- | --- |
| Per-entry TTL | Matches real volatility; frequently hit entries can still expire, which LRU alone never does | Another field, a sweeper, and a policy decision per entry; wrong TTLs silently cost hit rate |
| Caller-specified TTL | The application actually knows its domain | Requires callers to think about it; most will send nothing and take the default |
| Classifier-assigned TTL | Automatic and reasonably accurate | An extra model call per write, partly defeating the point; needs its own quality monitoring |
| Tag-based invalidation | Cheap, precise, matches the real "a document changed" use case | Requires callers to tag at write time; untagged entries are unreachable in bulk |
| Semantic-region invalidation | Handles "everything about X" with no prior tagging | Radius is guesswork; easy to over-delete; needs a mandatory dry run |
| Adaptive threshold | Replaces a documented guess with a measurement; can be per-segment | Needs a feedback pipeline that may not exist; loops can ratchet; a moving threshold makes incidents harder to reason about |
| Exploration fraction | Keeps the feedback signal alive near the decision boundary | Deliberately serves some matches you believe are below quality bar |
| Shadow mode | The only way to measure hit *quality* before trusting the cache | Full LLM cost with zero latency benefit; needs sampling and a time bound |
| Permanent 1% shadow | Catches quality drift as the prompt distribution changes | Ongoing cost forever, for a signal that is usually quiet |

**When the current design is right:** a static threshold and pure LRU are fine
when a wrong hit is cheap and a human is in the loop — which describes this
project today. The moment cached responses reach end users without review, the
false-positive rate stops being a curiosity and becomes the number that matters
most.

---

**Related:** [observability.md](observability.md) (the similarity-score histogram
that feeds threshold tuning) · [embeddings.md](embeddings.md) (thresholds must be
recalibrated per embedding space) · [interfaces.md](interfaces.md) (cache-control
headers and the feedback endpoint) · [storage.md](storage.md) (Redis provides
TTL natively) · [indexing.md](indexing.md) (invalidation means index tombstones)
