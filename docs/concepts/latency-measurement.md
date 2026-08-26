# Measuring latency

## The problem it solves

A cache exists to be faster than the thing it replaces. "Faster" needs a
number, and the obvious one — average time per lookup — turns out to be close
to useless for this particular system. Understanding why is what shaped the
`/stats` latency reporting in increment 4.

## Why the clock matters

Python offers several clocks and they are not interchangeable:

- `time.time()` is wall-clock time. It can jump backwards when NTP corrects the
  system clock, or when someone changes the timezone. A negative duration is a
  real possibility.
- `time.monotonic()` never goes backwards, but its resolution is only
  guaranteed to be "good enough for scheduling."
- `time.perf_counter()` is monotonic *and* the highest-resolution clock the
  platform offers — on Windows it wraps `QueryPerformanceCounter`, giving
  sub-microsecond resolution.

For durations short enough that a millisecond matters, `perf_counter()` is the
correct choice, and it is what `Cache.lookup` uses. The others measure "what
time is it," not "how long did that take."

## Why an average was the wrong first instinct

An average is a good summary when the thing being measured comes from a single
population. This cache does not have one population — it has two, and they are
separated by roughly three orders of magnitude.

Measured on this project, with one entry in the cache:

| Path | What it does | Time |
| --- | --- | --- |
| Exact hit | One `OrderedDict` lookup | **0.015 ms** |
| Semantic hit | Embed the query, then scan every stored vector | **23.5 ms** |
| Miss | Same work as a semantic hit, ending in no match | **23.2 ms** |

That is a ~1,500x gap, and it exists because the exact-match fast path skips the
embedding model entirely — the two branches do genuinely different amounts of
work, which is the whole point of the two-tier design from increment 2.

Now consider the average across all three above: **15.6 ms**. That number
describes no actual behavior of the system. No lookup takes 15.6 ms. Worse, it
moves for the wrong reasons:

- If traffic shifts toward repeated identical prompts, the average drops —
  without the cache having become faster in any way.
- If the cache genuinely regresses (say the scan gets slower), but exact hits
  simultaneously become more common, the average can *improve* while the system
  gets worse.

A statistic that moves when your traffic changes and stays still when your code
changes is measuring the workload, not the software. This is the general lesson:
**averaging across a bimodal distribution produces a number that describes
neither mode.**

The fix is to report each population separately. `Cache.latency` keeps one
`LatencyStats` per outcome — `exact`, `semantic`, `miss` — so each mean
summarizes a set of lookups that actually did comparable work. The combined
`overall` figure is still reported, because it is the first thing anyone asks
for, but it should be read as "what did the average request cost," not "how fast
is the cache."

## Mean, and what it hides

Within a single bucket, the mean is computed the cheap way: keep a running
`count` and `total_ms`, divide on demand. This is O(1) in both time and memory
regardless of how many lookups have happened, which is why `LatencyStats` stores
two numbers rather than a list of samples.

The cost of that choice is that **only the mean is recoverable**. Percentiles —
p50, p95, p99 — cannot be derived from a sum and a count, and percentiles are
what production latency work actually cares about. The reason is that a mean is
dragged around by outliers in a way that hides the user experience: if 99
lookups take 1 ms and one takes 500 ms, the mean is 6 ms, which sounds fine
while one in a hundred requests is visibly janky. p99 would report 500 ms and
tell the truth.

Getting percentiles requires retaining information: either a bounded sample of
recent measurements (a `collections.deque` with `maxlen`, sorted on demand) or a
histogram with pre-chosen buckets, which is what Prometheus does. Both cost more
memory and more code than two floats.

For this increment, the mean is enough — with a handful of test lookups, a "p99"
is just "the slowest one," which is noise rather than signal. Percentiles become
worth building in increment 6, when the benchmark script generates enough real
samples for a tail to exist.

## What this means for the project

Two practical consequences worth carrying forward:

1. **The exact-match fast path is empirically justified.** Increment 2's
   `decisions.md` argued it was worth having on cost grounds without a
   measurement. 0.015 ms versus 23.5 ms is that measurement, and the fast path
   is roughly 1,500x cheaper than the semantic one.
2. **The embedding call dominates everything.** A semantic lookup against a
   single-entry cache still takes ~23 ms, and almost all of it is
   `SentenceTransformer.encode()`, not the cosine scan. That is worth
   remembering before optimizing the scan: at v1 sizes, the scan is not the
   bottleneck and making it faster would be optimizing the wrong 1%.

## Related

- `cosine-similarity.md` — the comparison performed inside the scan being timed
- `../decisions.md` — why latency is measured inside `Cache`, and why it is
  bucketed by outcome
