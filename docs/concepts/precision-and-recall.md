# Precision and recall (and why a hit rate alone is meaningless)

## The problem it solves

The cache reports a hit rate. Increment 6 measured 83.2%. The question that
number can't answer on its own is whether those hits were *right*.

Lowering `SIMILARITY_THRESHOLD` always increases the hit rate. At 0.50 the same
workload hits 89%. Set it to 0.0 and every lookup hits — a 100% hit rate, a 100%
reduction in LLM calls, and a cache that returns an arbitrary stored answer to
every question ever asked. Every metric the cache reported before increment 6
would have looked perfect.

So hit rate is a number you can move at will without improving anything. It
needs a counterweight.

## The four outcomes

Every lookup falls into one of four boxes, and you need labelled data — prompts
where you already know which ones *should* match — to tell them apart:

|  | Cache said "hit" | Cache said "miss" |
| --- | --- | --- |
| **Should match** | true positive — money saved | false negative — savings missed |
| **Shouldn't match** | **false positive — wrong answer served** | true negative — correct |

The two errors are not symmetric, which is the important part.

- A **false negative** costs money. You call the LLM when you didn't need to.
  The user gets a correct answer, slightly slower and more expensively. Nobody
  notices.
- A **false positive** costs correctness. The user is confidently served an
  answer to a question they didn't ask.

## The two ratios

**Precision** — of the hits you served, how many were right?

```
precision = true positives / (true positives + false positives)
```

This is the quality of what the cache actually returns. It's the number that
belongs beside the hit rate.

**Recall** — of the matches that existed to be found, how many did you catch?

```
recall = true positives / (true positives + false negatives)
```

This is the opportunity captured. In a cache, recall drives the savings.

They trade off against each other, and the threshold is the dial. Raise it and
precision goes up while recall falls; lower it and the reverse. There is no
setting that maximizes both, which is why "what should the threshold be?" has no
answer until you've decided how much a wrong answer costs relative to a missed
saving.

## What the measurement showed

The increment 6 sweep, three seeds, 500 requests each:

| threshold | hit rate | precision |
| --- | --- | --- |
| 0.50 | 89.0% | 90.8–94.6% |
| 0.65 | 86.0% | 95.3–97.5% |
| **0.70** | **84.8–85.4%** | **98.4–99.3%** |
| 0.80 | 81.8–83.2% | 98.3–99.3% |
| 0.90 | 78.6–79.2% | 100% |

Two things fall out of this that argument alone wouldn't have settled:

**There's a knee, and it's at 0.70.** Between 0.65 and 0.70, false positives
roughly double — that's the point where the score distributions of "genuinely
the same question" and "merely similar wording" start overlapping. Above 0.70,
raising the threshold buys no extra precision until 0.85, but costs hit rate
every step. So 0.70 is the lowest threshold that still holds quality, and it
dominates 0.80 outright: same false positives, 2-3 points better hit rate.

**At 0.90 precision is perfect and the semantic layer is doing nothing.**
Semantic hits fall to nearly zero, and the 78.8% hit rate is entirely exact
matches. A threshold high enough to be perfectly safe has turned the semantic
cache back into the exact-match cache from increment 1.

## The asymmetry that's specific to caching

Standard precision/recall analysis treats each error as an independent event.
For a cache, false positives are worse than that, for a reason that only shows
up once you watch the trace:

**A false positive prevents its own correction.** When a prompt wrongly matches
an existing entry, it's served that entry's answer — so it is never stored. The
next time the same prompt arrives, it matches wrongly again, for exactly the
same reason. The wrong answer permanently shadows the entry that should have
been created.

Increment 6 saw this directly: "How do I center a div vertically in CSS?" scored
0.8743 against the *horizontal* entry, was served the wrong answer, and repeated
that error on every subsequent occurrence. A false negative, by contrast,
self-corrects immediately — the miss triggers a `put()`, and the entry exists
from then on.

So the two errors don't just differ in kind, they differ in persistence. One
heals itself; the other entrenches. That's an argument for erring toward the
higher threshold when the two look close on paper.

## Where this goes next

Choosing a threshold from a curve like this is a real technique with a real
name: pick the operating point on the precision-recall curve that meets a
precision target — "the lowest threshold holding precision above 98%" is a
policy, where "0.8 felt right" is not.

Doing that continuously, from live feedback rather than a one-off benchmark, is
what `future-work/lifecycle.md` describes as an adaptive threshold. The
distribution of similarity scores that makes it possible is the histogram
described in `future-work/observability.md`.

## Related

- `latency-measurement.md` — the same lesson in a different dimension: a single
  aggregate number that hides its distribution tells you very little
- `../decisions.md` — the threshold entries, and what increment 6 measured
- `../build-log.md` — the increment 6 entry, with the full sweep
