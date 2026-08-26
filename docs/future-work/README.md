# Future Work: A Production-Grade Semantic Cache

**This is a design document, not a roadmap and not a description of what
exists.** Nothing here is implemented. The working code in this repository is
the deliberately simple v1 described in `../architecture.md` — an in-memory
`OrderedDict`, a brute-force cosine scan, and a single-process FastAPI app.
That stays exactly as it is. These files describe what a production version
would look like if someone wanted to take it there, and — more importantly —
*why* each piece would be built that way.

## The vision

A self-hostable, provider-agnostic semantic caching layer that any team can
drop in front of any LLM, cloud or local, without changing a line of
application code. It speaks the OpenAI chat-completions dialect so existing
clients only change a base URL; it plugs into production storage (Redis,
Postgres + pgvector, S3) and real vector indexes (HNSW, IVF, PQ) through
configuration rather than code changes; and it ships with the auth, metrics,
tracing, and deployment artifacts a team needs to actually run it. The goal
is a cache that measurably cuts LLM spend and latency while being honest —
through shadow mode, quality feedback, and cost accounting — about when it is
serving a wrong answer.

## Index

| Area | What it covers |
| --- | --- |
| [storage.md](storage.md) | Pluggable `StorageBackend`: in-memory, Redis, Postgres + pgvector, S3 cold snapshots. Write-ahead logging vs. periodic snapshots. |
| [indexing.md](indexing.md) | Pluggable `VectorIndex`: HNSW, IVF, product quantization — and why brute force stays correct below ~50k entries. |
| [embeddings.md](embeddings.md) | Local vs. API embedding providers, embedding-space versioning, and how to migrate models without silently corrupting every comparison. |
| [distributed.md](distributed.md) | Consistent-hash sharding (and why semantic search resists it), leader-follower replication, multi-tenant namespaces, cache warming. |
| [lifecycle.md](lifecycle.md) | Per-entry TTL, explicit and tag-based invalidation, adaptive similarity thresholds driven by feedback, shadow mode. |
| [interfaces.md](interfaces.md) | OpenAI-compatible proxy mode, a published Python SDK, and streaming capture/replay. |
| [observability.md](observability.md) | Prometheus metrics, OpenTelemetry tracing, and a cost-savings dashboard that isn't a vanity metric. |
| [security.md](security.md) | API keys, rate limiting, RBAC, cache-specific abuse (poisoning, timing oracles, fill attacks), TLS. |
| [deployment.md](deployment.md) | Dockerfile, docker-compose, Helm chart, health probes, layered configuration. |

## How each file is structured

Every file follows the same four sections:

1. **Current state** — what this project does today, referencing real files
   and symbols in the codebase.
2. **Production design** — the concrete design, naming actual libraries and
   tools rather than concepts.
3. **Why it matters** — what breaks, or what is left on the table, without it.
4. **Tradeoffs** — the honest costs, and the cases where the simple current
   approach is genuinely the better choice.

## Reading order

The dependencies run roughly: [storage.md](storage.md) and
[embeddings.md](embeddings.md) define what is stored and how it is
represented; [indexing.md](indexing.md) determines how it is searched;
[distributed.md](distributed.md) scales that across machines;
[lifecycle.md](lifecycle.md) governs when entries die and how quality is
measured; [interfaces.md](interfaces.md) is how anyone actually uses it; and
[observability.md](observability.md), [security.md](security.md), and
[deployment.md](deployment.md) are what make it operable by someone other
than its author.

## A note on scope discipline

Almost none of this belongs in v1. The current design decisions —
brute-force scan, count-based capacity, a hardcoded `0.8` threshold — are
recorded in `../decisions.md` with the reasoning that they should be revisited
against measured data, not guesses. This directory exists so that reasoning
has somewhere concrete to point, not so the v1 scope creeps to meet it.
