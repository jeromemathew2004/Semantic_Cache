# Observability

> Part of [Future Work](README.md). Design only — none of this is implemented.

## Current state

`GET /stats` in `app/main.py` returns a point-in-time snapshot assembled from
`Cache`'s counters: `size`, `hits`, `misses`, and a `hit_rate` computed as
`hits / (hits + misses)`. Increment 3 added an `evictions` counter that is
tracked but not yet exposed, and increment 4 is set to expose it alongside
latency measurements.

It is a good debugging endpoint and it has five structural limits:

- **No time dimension.** `hit_rate` is a lifetime average since process start.
  You cannot ask what it was at 3pm, whether it dropped after a deploy, or
  whether it is trending down. A lifetime average also becomes progressively
  less sensitive to recent change — after a million lookups, an hour of total
  failure barely moves it.
- **It resets on restart**, so every deploy erases the history.
- **It does not aggregate.** With multiple workers or replicas, each reports its
  own numbers and there is nowhere that sums them.
- **A mean hides the distribution.** This matters unusually much here, because
  lookup latency is strongly *bimodal*: an exact hit skips the embedder entirely
  and takes microseconds, while a semantic lookup or miss pays an embedding call
  and a scan and takes milliseconds. A single mean over both is a number that
  moves when the traffic mix changes, not when the cache does. (Increment 4's
  plan to bucket latency by outcome is the right instinct; this is the same idea
  carried to its conclusion.)
- **Nobody is watching.** There is no alerting, no dashboard, and no way to be
  told that something regressed.

## Production design

### Prometheus metrics

`prometheus-client` plus `prometheus-fastapi-instrumentator`, exposing
`/metrics`. The design principles matter more than the specific names.

**Export counters, never ratios.** `hit_rate` should not exist as a metric. Export
the numerator and denominator as monotonic counters and let PromQL compute the
ratio over whatever window the viewer wants:

```
semcache_lookups_total{result="exact|semantic|miss", namespace, model}
```

```promql
sum(rate(semcache_lookups_total{result=~"exact|semantic"}[5m]))
  / sum(rate(semcache_lookups_total[5m]))
```

This one change fixes three of the five limits above at once. It gives an
arbitrary time window, it aggregates correctly across replicas, and `rate()`
handles counter resets from restarts automatically. A gauge holding a
precomputed ratio can do none of these — you cannot average ratios across
instances and get a correct answer.

**Latency as a histogram with hand-picked buckets.**

```python
LOOKUP_DURATION = Histogram(
    "semcache_lookup_duration_seconds",
    "End-to-end cache lookup duration",
    labelnames=["result"],
    buckets=(0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.005,
             0.01, 0.025, 0.05, 0.1, 0.25, 1.0),
)
```

Prometheus's default buckets start at 5 ms, which puts every exact hit in the
first bucket and makes the fast path unmeasurable. The buckets above span
microseconds to a second, covering both modes of the distribution. Labelling by
`result` keeps the two modes separable rather than blended.

Two caveats worth writing down because they are commonly gotten wrong:
`histogram_quantile` interpolates within a bucket, so quantiles are only as
precise as the bucket edges; and quantiles must be computed *after* summing
buckets across instances (`histogram_quantile(0.99, sum by (le) (rate(...)))`),
never averaged across instances, because an average of p99s is not a p99.

**The similarity-score histogram is the underrated one.**

```
semcache_similarity_score_bucket{result="hit|miss"}
```

The distribution of best-match scores tells you whether the threshold is in the
right place. A large mass of misses sitting at 0.75-0.80 means hits are being
left on the table; a fat tail of hits at 0.80-0.82 is where false positives will
concentrate. This is the operational view of the tuning data
[lifecycle.md](lifecycle.md) needs, and it costs one histogram.

**The rest of the set:**

```
semcache_entries{namespace}                        gauge
semcache_memory_bytes{component="vectors|responses|index"}  gauge
semcache_evictions_total{reason="capacity|ttl|explicit"}    counter
semcache_embedding_duration_seconds{provider,model}         histogram
semcache_index_search_duration_seconds{index_type}          histogram
semcache_upstream_duration_seconds{provider,model}          histogram
semcache_upstream_errors_total{provider,status}             counter
semcache_index_tombstones_ratio                             gauge
semcache_storage_errors_total{backend,operation}            counter
```

Splitting embedding, index search, and upstream time separately is what turns "a
lookup got slow" into "the embedding provider got slow" without opening a trace.
`semcache_upstream_duration_seconds` also supplies the baseline the savings
calculation needs. `semcache_index_tombstones_ratio` is the alert that a rebuild
is due ([indexing.md](indexing.md)).

**Cardinality is the classic way to cause an outage with monitoring.** Never
label by prompt, prompt hash, cache key, user ID, or request ID — each distinct
value creates a permanent time series, and a metric labelled by prompt will
create millions and take down the Prometheus server. Keep labels to bounded
sets: result, model, provider, namespace (only with a bounded tenant count),
backend. If per-prompt detail is needed, that is what tracing and logs are for.

### OpenTelemetry tracing

`opentelemetry-instrumentation-fastapi` with an OTLP exporter to Jaeger, Tempo,
Honeycomb, or Datadog. One request produces a span tree:

```
POST /v1/chat/completions                     42.1 ms
├── cache.lookup                              12.4 ms
│   ├── cache.exact_check                      0.1 ms
│   ├── embedding.encode                       9.8 ms
│   ├── index.search                           1.9 ms
│   └── storage.get                            0.6 ms
└── upstream.chat_completions                 (skipped — cache hit)
```

Span attributes carry what metrics cannot, because cardinality is not a concern
in traces: `cache.result`, `cache.similarity`, `cache.entry_age_seconds`,
`cache.match_type`, `cache.namespace`, plus OpenTelemetry's `gen_ai.*` semantic
conventions (`gen_ai.request.model`, `gen_ai.usage.input_tokens`,
`gen_ai.usage.output_tokens`) so the data joins with whatever else in the
organization already emits them.

Two details that make tracing genuinely useful rather than decorative:

- **Propagate incoming trace context.** If the caller sends a `traceparent`
  header, the cache's spans become children of the caller's trace, so an
  application developer sees the cache lookup inside their own request trace
  rather than in a separate system.
- **Emit exemplars.** Prometheus histograms can attach a sampled trace ID to a
  bucket observation. That is the link that turns "p99 spiked at 14:02" into one
  click through to an actual slow request. Without exemplars, the metrics and
  traces are two disconnected tools.

Sample aggressively — 1-5% of successful requests, 100% of errors and of
anything above a latency threshold (tail-based sampling, if the collector
supports it).

### Cost-savings dashboard

The metric that justifies the project's existence to anyone holding a budget.

On every hit, credit the cost of the upstream call that did not happen:

```
semcache_cost_saved_usd_total{model, provider, namespace}      counter
semcache_tokens_saved_total{model, direction="input|output"}   counter
semcache_latency_saved_seconds_total{model}                    counter
```

The calculation needs the token counts of the *cached* response, which is why
`usage` must be captured at write time ([interfaces.md](interfaces.md)):

```
saved = input_tokens / 1e6 * price_per_mtok_in
      + output_tokens / 1e6 * price_per_mtok_out
```

**Pricing must be config, not code.** Prices change, and every provider has its
own table. Rather than maintaining one, reuse LiteLLM's
`model_prices_and_context_window.json`, which is actively maintained and covers
essentially every commercial model. Ship it as a mounted file with an override
path, so a team with negotiated rates can substitute their own.

For self-hosted models, the same arithmetic runs on different units: measure
GPU-seconds saved (upstream p50 duration multiplied by hits) and multiply by the
instance's hourly rate divided by 3600. Less precise, but it converts a hit rate
into a number a capacity planner can use.

**Latency saved** is the other half, and often the more persuasive one for
product teams: `upstream_p50 - cache_hit_duration`, accumulated per hit.

**The honesty requirement.** "Cost saved" silently assumes two things: that the
request would otherwise have been made, and that the cached answer was
acceptable. The first is usually fine. The second is exactly what
[lifecycle.md](lifecycle.md) exists to measure. A dashboard reporting savings
without a false-positive rate next to it creates pressure to lower the threshold
— which increases reported savings *and* increases wrong answers, with only one
of those two visible. The savings panel and the quality panel belong on the same
screen, and the headline number should arguably be discounted by the measured
false-positive rate.

### Dashboards, alerts, and logs

Grafana dashboards as code — JSON in the repository, provisioned via the Helm
chart ([deployment.md](deployment.md)) — so they are reviewable and survive a
cluster rebuild.

Alerts worth having: hit rate dropping more than X% week over week (a sign of
drift or a bad deploy); p99 lookup latency above the budget; upstream error rate;
eviction rate spiking (undersized cache, or a fill attack — see
[security.md](security.md)); index tombstone ratio above the rebuild threshold;
and storage backend unreachable.

Structured JSON logging via `structlog`, with the trace ID in every line so logs
and traces join. **Do not log prompts or responses by default.** They are user
content, they may contain PII, and a log aggregator is a much less controlled
environment than the cache itself. Offer prompt logging as an explicit opt-in
with a truncation limit, and redact by default
([security.md](security.md)).

## Why it matters

- **You cannot tune what you cannot see.** Every open question in this project —
  the right threshold, the right capacity, whether an index is worth it — is an
  empirical question, and `../decisions.md` repeatedly and correctly defers them
  to measurement. This is the measurement infrastructure those deferrals point at.
- **A cache fails quietly.** When it breaks, nothing errors. Requests still
  succeed; they just cost more and take longer. Without a hit-rate time series,
  a cache that stopped working after a deploy can go unnoticed for weeks while
  billing climbs.
- **The bimodal latency distribution makes averages actively misleading here.**
  A mean over exact hits and full semantic lookups is a weighted average of two
  populations three orders of magnitude apart. It will move sharply when traffic
  mix changes and barely move when the cache genuinely regresses.
- **The cost metric is what keeps the project funded.** It is the only number in
  the system that a non-engineer will ask about.

## Tradeoffs

| Decision | In favor | Against |
| --- | --- | --- |
| Counters over exported ratios | Arbitrary windows, correct cross-replica aggregation, restart-safe | Consumers must write PromQL; `/stats` was directly readable by a human with curl |
| Histograms over means | Reveals p95/p99 and the bimodal shape | More series per metric; quantiles are bucket-interpolated approximations; buckets must be chosen up front |
| Custom latency buckets | Default buckets make the microsecond fast path invisible | Hand-tuned to today's distribution; wrong after a major performance change |
| Similarity-score histogram | Directly shows whether the threshold is placed well | Another metric that needs someone to actually look at it |
| Keeping `/stats` alongside `/metrics` | Zero-dependency debugging; nice for local development | Two code paths reporting overlapping numbers, which will drift |
| OpenTelemetry tracing | Per-request causality; joins with the caller's trace | A collector to run; sampling decisions; real overhead if unsampled |
| Exemplars | The link from a metric spike to a specific request | Requires collector and backend support; extra plumbing |
| Cost-savings dashboard | Makes the value legible to non-engineers | Depends on a pricing table that goes stale; a vanity metric unless shown next to false-positive rate |
| Not logging prompts by default | Avoids PII sprawl into log aggregators | Makes debugging a specific bad match harder; requires an opt-in path |

**When the current design is right:** a single process on one machine with a
human watching curl output. `GET /stats` answers "is it working" instantly with
no dependencies, and for a learning project that is the correct amount of
observability. The counters it already tracks are, notably, exactly the right
primitives — the production change is mostly about *how they are exported*, not
what is being counted.

---

**Related:** [lifecycle.md](lifecycle.md) (the quality metrics that must sit
beside the savings number) · [interfaces.md](interfaces.md) (token usage
captured at write time; `x-cache` response headers) ·
[deployment.md](deployment.md) (ServiceMonitor and provisioned dashboards) ·
[security.md](security.md) (prompt redaction in logs and traces)
