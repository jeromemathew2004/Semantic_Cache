"""Increment 6: measure the cache against a realistic workload.

Run from the repository root:

    python benchmarks/run_benchmark.py
    python benchmarks/run_benchmark.py --requests 1000 --seed 7

Two phases, because they need different things from the embedder:

* **Headline run** — the real ``Cache`` with the real embedder at the
  configured threshold. Every latency number in the report comes from here.
* **Threshold sweep** — the same trace replayed at many thresholds, with the
  embedder wrapped in a memoizing decorator so each unique prompt is embedded
  once instead of once per threshold. Latency there is meaningless and isn't
  reported; only hit rate and correctness are.

Nothing in ``app/`` is modified or monkeypatched. The sweep works by injecting
a different ``EmbeddingProvider`` — which is exactly what that protocol exists for.
"""

import argparse
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.cache import DEFAULT_MAX_SIZE, SIMILARITY_THRESHOLD, Cache  # noqa: E402
from app.embeddings import EmbeddingProvider, get_default_embedder  # noqa: E402
from benchmarks.workload import Request, build_trace  # noqa: E402

SWEEP_THRESHOLDS = (
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75,
    0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99,
)


class MemoizingEmbedder:
    """Wraps a real embedder and caches vectors by text.

    Only used for the threshold sweep, where the same trace is replayed a dozen
    times: without this, every replay would re-embed every prompt and the sweep
    would dominate the runtime. It deliberately does *not* touch the headline
    run, where embedding cost is one of the things being measured.
    """

    def __init__(self, inner: EmbeddingProvider) -> None:
        self._inner = inner
        self._vectors: dict[str, object] = {}
        self.name = inner.name

    def embed(self, text: str):
        if text not in self._vectors:
            self._vectors[text] = self._inner.embed(text)
        return self._vectors[text]


@dataclass
class Outcome:
    """What actually happened for one request."""

    request: Request
    match_type: str  # "exact" | "semantic" | "miss"
    similarity: float | None
    served_cluster: str | None
    elapsed_ms: float

    @property
    def hit(self) -> bool:
        return self.match_type != "miss"

    @property
    def false_positive(self) -> bool:
        """A hit that served an answer from a different cluster — i.e. the
        cache confidently returned the wrong response."""
        return self.hit and self.served_cluster != self.request.cluster_id


def _answer_for(cluster_id: str) -> str:
    """Stand-in for the LLM call. The cluster ID is encoded in the response so
    that a later hit reveals *which* entry matched, which is what makes
    false-positive detection possible without changing `Cache`."""
    return f"answer::{cluster_id}"


def _cluster_of(response: str) -> str:
    return response.split("::", 1)[1]


def run_trace(
    trace: list[Request],
    threshold: float,
    max_size: int,
    embedder: EmbeddingProvider | None = None,
) -> tuple[Cache, list[Outcome], float]:
    """Replay the trace through a fresh cache, using the real wrapper pattern:
    look up, and on a miss call the 'LLM' and store the result.

    Returns the cache, per-request outcomes, and total time spent in ``put``
    (which is real cache overhead paid on every miss, on top of the lookup)."""
    cache = Cache(embedder=embedder, threshold=threshold, max_size=max_size)
    outcomes: list[Outcome] = []
    put_ms = 0.0

    for request in trace:
        start = time.perf_counter()
        result = cache.lookup(request.prompt)
        elapsed_ms = (time.perf_counter() - start) * 1000

        if result.hit:
            served = _cluster_of(result.response)
        else:
            served = None
            put_start = time.perf_counter()
            cache.put(request.prompt, _answer_for(request.cluster_id))
            put_ms += (time.perf_counter() - put_start) * 1000

        outcomes.append(
            Outcome(
                request=request,
                match_type=result.match_type or "miss",
                similarity=result.similarity,
                served_cluster=served,
                elapsed_ms=elapsed_ms,
            )
        )

    return cache, outcomes, put_ms


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = int(round((pct / 100) * (len(ordered) - 1)))
    return ordered[max(0, min(len(ordered) - 1, index))]


def _fmt(value: float | None, spec: str = "8.3f") -> str:
    return "       —" if value is None else format(value, spec)


def report_headline(
    cache: Cache,
    outcomes: list[Outcome],
    put_ms: float,
    threshold: float,
    llm_latency_ms: float,
) -> None:
    total = len(outcomes)
    hits = [o for o in outcomes if o.hit]
    exact = [o for o in outcomes if o.match_type == "exact"]
    semantic = [o for o in outcomes if o.match_type == "semantic"]
    misses = [o for o in outcomes if not o.hit]
    false_positives = [o for o in hits if o.false_positive]

    print("\n== Trace composition (as constructed) " + "=" * 34)
    for kind in ("novel", "exact_repeat", "paraphrase"):
        n = sum(1 for o in outcomes if o.request.kind == kind)
        print(f"  {kind:<14} {n:>5}  ({n / total:6.1%})")
    print(f"  {'TOTAL':<14} {total:>5}")

    print("\n== Outcomes (measured) " + "=" * 49)
    for label, group in (
        ("exact hit", exact),
        ("semantic hit", semantic),
        ("miss", misses),
    ):
        print(f"  {label:<14} {len(group):>5}  ({len(group) / total:6.1%})")
    print(f"  {'HIT RATE':<14} {len(hits):>5}  ({len(hits) / total:6.1%})")

    print("\n== Correctness " + "=" * 57)
    print(f"  hits served                {len(hits):>5}")
    print(f"  false positives (wrong answer served)  {len(false_positives):>5}", end="")
    if hits:
        print(f"  ({len(false_positives) / len(hits):.1%} of hits)")
    else:
        print()
    missed_paraphrases = [
        o for o in outcomes if o.request.kind == "paraphrase" and not o.hit
    ]
    print(
        f"  paraphrases that missed    {len(missed_paraphrases):>5}"
        "   (savings left on the table)"
    )
    if false_positives:
        print("\n  worst false positives (highest confidence, still wrong):")
        for o in sorted(
            false_positives, key=lambda x: x.similarity or 0, reverse=True
        )[:5]:
            print(f"    {o.similarity:.4f}  {o.request.prompt[:64]}")
            print(f"              served answer from cluster {o.served_cluster!r}")

    print("\n== Latency per path " + "=" * 52)
    print(f"  {'path':<10} {'count':>6} {'mean ms':>10} {'p50':>8} {'p95':>8} {'p99':>8}")
    for path in ("exact", "semantic", "miss"):
        stats = cache.latency[path]
        samples = [o.elapsed_ms for o in outcomes if o.match_type == path]
        print(
            f"  {path:<10} {stats.count:>6} {_fmt(stats.mean_ms, '10.3f')} "
            f"{_fmt(_percentile(samples, 50))} {_fmt(_percentile(samples, 95))} "
            f"{_fmt(_percentile(samples, 99))}"
        )
    overall = cache.overall_latency
    all_samples = [o.elapsed_ms for o in outcomes]
    print(
        f"  {'overall':<10} {overall.count:>6} {_fmt(overall.mean_ms, '10.3f')} "
        f"{_fmt(_percentile(all_samples, 50))} {_fmt(_percentile(all_samples, 95))} "
        f"{_fmt(_percentile(all_samples, 99))}"
    )
    print("  (mean from Cache.latency; percentiles from the runner's own samples)")

    print("\n== LLM calls " + "=" * 59)
    llm_calls = len(misses)
    print(f"  no-cache baseline          {total:>5}")
    print(f"  with cache                 {llm_calls:>5}")
    print(
        f"  avoided                    {total - llm_calls:>5}"
        f"  ({(total - llm_calls) / total:.1%} reduction)"
    )
    print("  (identical to hit rate by construction — every miss is one call)")

    lookup_ms = sum(o.elapsed_ms for o in outcomes)
    overhead_ms = lookup_ms + put_ms
    baseline_ms = total * llm_latency_ms
    cached_ms = llm_calls * llm_latency_ms + overhead_ms

    print(f"\n== Wall clock, assuming {llm_latency_ms:.0f} ms per LLM call " + "=" * 26)
    print("  (the LLM latency is an ASSUMPTION; everything else is measured)")
    print(f"  baseline: {total} calls               {baseline_ms / 1000:>9.2f} s")
    print(f"  cached:   {llm_calls} calls + overhead      {cached_ms / 1000:>9.2f} s")
    print(f"    of which cache overhead          {overhead_ms / 1000:>9.2f} s")
    print(f"      lookups                        {lookup_ms / 1000:>9.2f} s")
    print(f"      puts (re-embeds on every miss) {put_ms / 1000:>9.2f} s")
    saved = baseline_ms - cached_ms
    print(f"  net saved                          {saved / 1000:>9.2f} s"
          f"  ({saved / baseline_ms:.1%})")
    if misses:
        miss_lookup_ms = cache.latency["miss"].mean_ms or 0.0
        mean_put_ms = put_ms / len(misses)
        print(
            f"\n  Marginal cost of one miss: {miss_lookup_ms:.1f} ms lookup"
            f" + {mean_put_ms:.1f} ms put = {miss_lookup_ms + mean_put_ms:.1f} ms"
            " of cache work before the LLM call even starts."
        )
        print(
            "  Note the prompt is embedded TWICE on a miss — once by lookup(),"
            "\n  once again by put(). Roughly half that overhead is redundant."
        )

    print("\n== Cache state " + "=" * 57)
    print(f"  entries      {cache.size:>5} / {cache.max_size}")
    print(f"  evictions    {cache.evictions:>5}")
    print(f"  threshold    {threshold}")


def report_sweep(trace: list[Request], max_size: int, configured: float) -> None:
    """Replay the trace at each threshold with a memoizing embedder."""
    shared = MemoizingEmbedder(get_default_embedder())
    thresholds = sorted(set(SWEEP_THRESHOLDS) | {configured})

    print("\n== Threshold sweep " + "=" * 53)
    print("  (memoized embeddings — latency here is not meaningful)")
    print(
        f"\n  {'thresh':>7} {'hit rate':>9} {'exact':>7} {'seman':>7} "
        f"{'false+':>7} {'precision':>10} {'llm calls':>10}"
    )
    total = len(trace)
    for threshold in thresholds:
        _, outcomes, _ = run_trace(trace, threshold, max_size, embedder=shared)
        hits = [o for o in outcomes if o.hit]
        fps = [o for o in hits if o.false_positive]
        exact = sum(1 for o in outcomes if o.match_type == "exact")
        semantic = sum(1 for o in outcomes if o.match_type == "semantic")
        precision = (len(hits) - len(fps)) / len(hits) if hits else 1.0
        marker = " <- current" if threshold == configured else ""
        print(
            f"  {threshold:>7.3f} {len(hits) / total:>8.1%} {exact:>7} {semantic:>7} "
            f"{len(fps):>7} {precision:>9.1%} {total - len(hits):>10}{marker}"
        )
    print(
        "\n  precision = share of hits that served the right cluster's answer."
        "\n  Reading this table is the point: hit rate always rises as the"
        "\n  threshold falls, so it only means something next to precision."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=SIMILARITY_THRESHOLD)
    parser.add_argument("--max-size", type=int, default=DEFAULT_MAX_SIZE)
    parser.add_argument("--llm-latency-ms", type=float, default=800.0)
    parser.add_argument("--no-sweep", action="store_true")
    args = parser.parse_args()

    trace = build_trace(n_requests=args.requests, seed=args.seed)
    unique = len({r.prompt for r in trace})

    print("=" * 72)
    print("Semantic cache benchmark")
    print("=" * 72)
    print(f"  requests {args.requests}   unique prompts {unique}   seed {args.seed}")
    print(f"  model {get_default_embedder().name}   threshold {args.threshold}"
          f"   max_size {args.max_size}")

    started = time.perf_counter()
    cache, outcomes, put_ms = run_trace(trace, args.threshold, args.max_size)
    report_headline(cache, outcomes, put_ms, args.threshold, args.llm_latency_ms)

    if not args.no_sweep:
        report_sweep(trace, args.max_size, args.threshold)

    print(f"\nBenchmark completed in {time.perf_counter() - started:.1f} s.")


if __name__ == "__main__":
    main()
