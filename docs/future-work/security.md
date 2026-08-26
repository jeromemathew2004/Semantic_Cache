# Security

> Part of [Future Work](README.md). Design only — none of this is implemented.

## Current state

There is none, which is the correct amount for a localhost learning project and
worth stating precisely so the gap is not underestimated:

- **No authentication.** Every endpoint in `app/main.py` is open. Anyone who can
  reach the port can read every cached prompt and response, and can write
  arbitrary entries.
- **No authorization or tenancy.** One global `cache` object, one keyspace.
- **No rate limiting.** A loop over `POST /cache/lookup` with unique prompts
  drives an embedding model call per request and evicts the entire cache.
- **No TLS.** `uvicorn` over plain HTTP; every prompt and response crosses the
  network in cleartext.
- **Validation is type-checking only.** Pydantic confirms `prompt` is a string.
  There is no length bound, so a 50 MB prompt is accepted and handed to the
  embedding model.

The thing worth internalizing: **this service accumulates a durable, indexed,
searchable archive of everything users have asked an LLM, together with the
answers.** That is a higher-value target than most application databases, and
the current posture assumes it is only ever reachable from `127.0.0.1`.

## Production design

### Authentication

**API keys** are the right baseline, and they fit the OpenAI-compatible surface
in [interfaces.md](interfaces.md) exactly — `Authorization: Bearer sc_live_...`
is what clients already send.

- **Format:** `sc_live_<32 bytes base62>` with a distinguishable prefix, so keys
  are recognizable in logs, greppable, and detectable by secret scanners (GitHub
  and GitLab both scan for known prefixes).
- **Storage:** store a hash, never the key. A note on the usual advice: for
  API keys, a fast hash (SHA-256) is acceptable, unlike for passwords. Passwords
  need Argon2id because they are low-entropy and brute-forceable; a 256-bit
  random key is not brute-forceable regardless of hash speed. Fast hashing also
  matters here because this runs on every request. Index a short prefix for
  lookup, then compare the full hash in constant time (`hmac.compare_digest`).
- **Lifecycle:** per-key scopes and namespace bindings, expiry dates, immediate
  revocation, rotation with an overlap window so a key can be replaced without
  downtime, and `last_used_at` so dormant keys can be found and pruned.

**JWT / OIDC** as a complement where an identity provider already exists —
`authlib` or `pyjwt` validating against a cached JWKS endpoint, with claims
carrying tenant and role. Better for human and SSO-backed access; worse for
long-lived service credentials.

**mTLS** for service-to-service traffic inside a mesh, where the sidecar handles
it and the application reads the peer identity from a header.

FastAPI's `Security()` dependency makes this a per-route dependency, and the
resolved principal — carrying `tenant_id`, scopes, and rate-limit class —
should flow through the request context rather than being re-derived.

### Rate limiting

Per-key token buckets, with one non-negotiable requirement: **the limiter state
must be shared.** `slowapi` and other in-process limiters are simply wrong the
moment there are two replicas, since each enforces the limit independently and
the effective limit becomes N times the configured one. Use a Redis-backed
limiter — the `limits` library, or a small Lua token-bucket script executed
atomically on Redis.

**Limit on cost, not just request count.** The three operations differ by orders
of magnitude:

| Operation | Cost |
| --- | --- |
| Exact hit | Microseconds, one dict lookup |
| Semantic hit or miss | An embedding call plus an index search |
| Miss with upstream proxy | The above, plus a full LLM call in real money |

A flat requests-per-minute cap either throttles cheap hits pointlessly or lets
expensive misses through freely. Charge weighted cost per request against the
bucket — 1 for a hit, 10 for a miss, more for an upstream proxy call — so a
client doing useful cache-friendly work is barely limited while one generating
unique prompts is throttled quickly. Separate buckets for requests, tokens, and
*write* operations.

Return `429` with `Retry-After` and `X-RateLimit-Limit` / `-Remaining` /
`-Reset`, matching what LLM SDKs already know how to back off against.

### RBAC and multi-tenancy

Roles, at minimum: `reader` (lookup only), `writer` (lookup and store), `admin`
(invalidate, stats, config), `tenant-admin` (scoped to one namespace).

**The rule that actually prevents breaches: `tenant_id` comes from the
authenticated principal, never from the request body or a query parameter.**
Accepting a client-supplied tenant identifier is the classic IDOR, and in a
semantic cache it means one customer reading another's prompts. Enforcement
belongs in the data layer — every `StorageBackend` call takes a namespace
([storage.md](storage.md)) and the composition layer fills it from the
principal, so a route that forgets to check cannot leak. Postgres row-level
security is worthwhile defense in depth for the pgvector backend: even a SQL
bug cannot cross the boundary.

### Cache-specific abuse

This is the section that does not appear in a generic API security checklist,
and it is where the interesting risks live.

**Cache poisoning.** With `PUT /cache` open, anyone can seed a prompt→response
pair. If that entry is later served to other users, an attacker controls what
"the LLM" says — the highest-impact attack against this system, and currently
trivial. Mitigations: in proxy mode, **only the proxy writes**, and entries
originate solely from verified upstream responses; entries are bound to the
tenant that created them and never served across tenants by default; and every
entry carries provenance (`written_by`, `source: upstream|manual`, upstream
request ID) so a poisoned batch can be identified and purged.

**Similarity-boundary probing.** An attacker who knows a victim's prompts exist
in a shared cache can craft queries designed to land just above the threshold
and harvest the cached responses. Note that tightening the threshold does not
fix this — it only requires the attacker to try harder. **Tenant isolation is the
fix**; a shared cross-tenant cache is the vulnerability.

**Timing side channel.** A hit returns in ~1 ms; a miss takes seconds. That
difference is trivially observable and turns the cache into a **membership
oracle**: an attacker can determine whether a given prompt has been asked, by
anyone, without any read access at all. In a shared deployment this leaks other
users' query patterns — for something like a medical or legal assistant, the
mere fact that a question was asked is sensitive.

Being honest about this one: **it cannot be fully closed**, because the latency
difference *is* the product. Partial mitigations: per-tenant partitioning
removes most of the value (you can only probe your own cache); rate limiting
slows enumeration; and for high-sensitivity deployments, an opt-in mode that
pads hit responses toward a floor latency, trading away part of the benefit for
uniformity. Document the residual risk rather than pretending it is solved.

**Cache-fill and eviction DoS.** Flooding unique prompts forces an embedding
call per request and evicts every legitimate entry — cheap for the attacker,
expensive for everyone. Mitigations: **per-tenant capacity quotas** rather than
one global LRU, so one tenant cannot evict another's entries; cost-weighted rate
limiting as above; and an **admission policy** — do not cache a prompt on first
sight, only after it has been seen N times, so one-shot floods never enter the
cache at all. TinyLFU (the admission filter used by Caffeine and Ristretto) is
the standard form of this: a frequency sketch decides whether a candidate is
worth admitting over the entry it would evict. It is also a genuine hit-rate
improvement independent of security.

**Stored prompt injection.** The cache stores upstream *responses*. If a response
contains injected instructions — because the original prompt manipulated the
model, or because retrieved content did — the cache **replays that payload to
every future matching request**. A one-shot injection becomes persistent, which
is a meaningful escalation of severity. Mitigations: treat cached content as
untrusted on read exactly as fresh model output is; optionally scan responses at
write time; and use shadow mode ([lifecycle.md](lifecycle.md)) to review what is
being stored before it is served.

**PII and data protection.** Prompts are user content, and the cache is a
durable, indexed copy of them — which pulls it into GDPR, CCPA, and internal
retention scope. Requirements that follow: deletion by subject needs the
invalidation API ([lifecycle.md](lifecycle.md)) *and* removal from the vector
index, every replica, **object-storage snapshots** ([storage.md](storage.md)),
and logs — snapshots being the part that is reliably forgotten. Also: encryption
at rest (backend-level, or application-level for the response field);
`presidio` or regex detectors flagging obvious PII with a configurable
do-not-cache policy; retention limits via TTL; and — worth stating explicitly —
using an API-based embedding provider means **every prompt is sent to a third
party** ([embeddings.md](embeddings.md)), which for some organizations settles
the local-vs-API question on its own.

**Input validation.** Beyond pydantic types:

- **Maximum prompt length** (e.g. 32 KB). Both a DoS control — embedding cost
  scales with input, and transformer attention scales quadratically — and a
  sanity bound.
- **Unicode normalization** (NFKC) plus stripping zero-width and bidirectional
  control characters. Two visually identical prompts differing by an invisible
  character produce different exact-match keys, which is a cheap way to bypass
  the fast path or pollute the cache with near-duplicates.
- **Maximum response size** before storing, so one enormous entry cannot consume
  the whole budget.
- **Request body size limits at the ASGI layer**, rejecting oversized payloads
  before they are parsed.
- **JSON depth and array-length limits** on the `messages` array in proxy mode.

### TLS

Terminate at the ingress — nginx, Traefik, or Envoy — or in-cluster with
`cert-manager` and Let's Encrypt. TLS 1.2 minimum, prefer 1.3; HSTS; modern
cipher suites only. Do **not** terminate TLS in uvicorn in production; it is
supported but the ingress does it better, handles rotation, and keeps
certificate material out of the application.

Equally important and more often missed: **encrypt the backend connections
too.** `rediss://` rather than `redis://`, and Postgres with
`sslmode=verify-full`. An unencrypted link from the app to Redis carries every
prompt and response in cleartext across the network, which undoes the front-door
TLS entirely.

Secrets — API keys, database URLs, upstream provider credentials — come from a
secret manager (Vault, AWS Secrets Manager, or Kubernetes secrets via a CSI
driver), never from the config YAML ([deployment.md](deployment.md)).

## Why it matters

- **The cache is a concentrated archive of user intent.** Individually, prompts
  are scattered across application logs. Here they are deduplicated, indexed,
  and semantically searchable — meaning an attacker with read access can query
  "everything anyone asked about acquisitions" by similarity. That is a
  qualitatively different exposure from an ordinary database dump.
- **Poisoning is a supply-chain attack on model output.** Downstream systems
  trust responses because they came from the LLM. A writable cache in that path
  is an unauthenticated way to put words in the model's mouth.
- **Injection persistence is an amplifier.** Without a cache, a successful
  injection affects one request. With one, it affects every semantically similar
  request until eviction.
- **Two mitigations are load-bearing across the whole document**: tenant
  isolation (which addresses boundary probing, timing oracles, and cross-tenant
  poisoning at once) and write-path restriction. Everything else is standard API
  hardening.

## Tradeoffs

| Decision | In favor | Against |
| --- | --- | --- |
| API keys | Simple, matches the OpenAI surface, works for services | Long-lived shared secrets; leak easily; need rotation and revocation machinery |
| Fast hash (SHA-256) for keys | Correct for high-entropy secrets; fast enough for the request path | Contradicts password-hashing advice, so it needs the reasoning written down |
| OIDC / JWT | Central identity, short-lived credentials, SSO | An IdP dependency; JWKS caching and clock-skew handling; awkward for machine clients |
| Redis-backed rate limiting | Correct across replicas | A Redis dependency in the auth path; adds latency to every request |
| Cost-weighted limits | Matches real resource consumption | Harder to explain to users than "100 requests per minute" |
| Tenant isolation by default | Closes poisoning, probing, and cross-tenant leaks in one move | Lower hit rate — shared entries genuinely would improve it; more index overhead |
| Admission policy (TinyLFU) | Blocks fill attacks and improves hit rate | Repeated-once prompts are never cached; another structure to size and tune |
| Timing-uniform responses | Closes the membership oracle | Discards the latency benefit that is the entire point; only defensible as opt-in |
| Response scanning at write | Catches stored injection and PII before it is served | Latency and cost per write; false positives silently reduce hit rate |
| Not logging prompts | Prevents PII sprawl into log aggregators | Debugging a specific bad match becomes much harder |

**When the current design is right:** bound to `127.0.0.1`, single user, no real
data. Adding auth to a localhost learning project is pure friction. The line to
watch is the first time this listens on a non-loopback interface or stores a
prompt someone else wrote — at that moment authentication and tenant isolation
stop being future work.

---

**Related:** [distributed.md](distributed.md) (namespace isolation is the
mechanism) · [lifecycle.md](lifecycle.md) (invalidation is required for deletion
requests) · [embeddings.md](embeddings.md) (API providers mean prompts leave the
deployment) · [interfaces.md](interfaces.md) (the proxy holds upstream
credentials) · [deployment.md](deployment.md) (secret management and TLS
termination)
