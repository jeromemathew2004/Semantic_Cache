# Deployment and Configuration

> Part of [Future Work](README.md). Design only — none of this is implemented.

## Current state

Running this project means having Python, the contents of `requirements.txt`,
and typing `uvicorn app.main:app` by hand. There is no container, no
orchestration manifest, no health endpoint, and no configuration system.

Configuration is module-level constants in `app/cache.py`:

```python
SIMILARITY_THRESHOLD = 0.8
DEFAULT_MAX_SIZE = 1000
```

Both are overridable via `Cache.__init__`, which the tests use — a good design
that stops one step short of being reachable from outside the process.
`app/main.py` constructs `Cache()` with no arguments, so in a real deployment
neither value can be changed without editing source and restarting.

`requirements.txt` lists six unpinned package names. `pip install -r
requirements.txt` today and next month can produce meaningfully different
dependency trees, which for a project pulling in `torch` transitively is not a
theoretical concern.

## Production design

### Dockerfile

Multi-stage, with two details specific to this project that dominate everything
else.

```dockerfile
# ---- builder ----
FROM python:3.12-slim AS builder
RUN pip install --no-cache-dir uv
WORKDIR /build
COPY requirements.lock .
# CPU-only torch: the difference between a ~700 MB and a ~2.5 GB image
RUN uv pip install --system --no-cache \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -r requirements.lock

# ---- model weights ----
FROM builder AS models
ENV HF_HOME=/opt/hf
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('all-MiniLM-L6-v2')"

# ---- runtime ----
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=2
RUN useradd --create-home --uid 10001 app
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=models --chown=app:app /opt/hf /opt/hf
COPY --chown=app:app app/ /srv/app/
USER app
WORKDIR /srv
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Install the CPU wheel of torch explicitly.** `pip install torch` pulls the
CUDA build by default, dragging in `nvidia-cudnn`, `nvidia-cublas`, and friends
— roughly 2 GB of GPU libraries that a CPU-only inference deployment will never
load. The `--extra-index-url .../whl/cpu` line is the single highest-impact line
in the file.

**Bake the model weights into the image.** Otherwise the first call to
`get_default_embedder()` downloads ~90 MB from huggingface.co at runtime. That
makes every cold start slow, makes startup depend on a third party being
reachable, and fails outright in an air-gapped or egress-restricted network.
Downloading at build time and setting `HF_HUB_OFFLINE=1` at runtime turns a
runtime dependency into a build-time one and guarantees no accidental network
call.

**Set `OMP_NUM_THREADS`.** PyTorch defaults to one thread per visible core. With
several uvicorn workers each spawning a full pool, the workers contend and
throughput drops below single-worker performance — a genuinely surprising
failure mode. Set it explicitly, sized against the container's CPU limit.

Also: pin dependencies with a lockfile (`uv pip compile` or `pip-tools`) so
builds are reproducible; run as a non-root user; add a `.dockerignore` (`.git`,
`.pytest_cache`, `docs`, `tests`); and order layers so the dependency install is
cached above the application copy.

### docker-compose

The self-hosting story for a small team, and the reason a `docker compose up`
that Just Works matters more than the Helm chart for adoption:

```yaml
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      SEMCACHE_STORAGE__BACKEND: redis
      SEMCACHE_STORAGE__REDIS__URL: redis://redis:6379/0
      SEMCACHE_CACHE__THRESHOLD: "0.82"
    depends_on:
      redis: {condition: service_healthy}
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request;urllib.request.urlopen('http://localhost:8000/health/live')"]
      interval: 10s
      timeout: 3s
      retries: 3
      start_period: 60s        # model load

  redis:
    image: redis:7-alpine
    command: ["redis-server", "--appendonly", "yes", "--maxmemory-policy", "allkeys-lru"]
    volumes: ["redis-data:/data"]
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]

  prometheus:
    image: prom/prometheus
    volumes: ["./deploy/prometheus.yml:/etc/prometheus/prometheus.yml:ro"]

  grafana:
    image: grafana/grafana
    volumes: ["./deploy/grafana/provisioning:/etc/grafana/provisioning:ro"]

volumes:
  redis-data:
```

Swap the `redis` service for `pgvector/pgvector:pg16` to exercise the Postgres
backend. `start_period` on the healthcheck matters: model loading takes seconds,
and without it Compose marks the container unhealthy before it has finished
starting.

### Helm chart

- **`Deployment`** for the stateless configuration (shared storage backend,
  index rebuilt or fetched at startup). **`StatefulSet`** only if a node owns
  local index state that should survive a restart.
- **`Service`**, **`Ingress`** (with `cert-manager` annotations for TLS —
  [security.md](security.md)).
- **`ConfigMap`** for the config YAML; **`Secret`** for API keys, database URLs,
  and upstream provider credentials, ideally projected from a secret manager via
  the Secrets Store CSI driver rather than stored in the cluster.
- **`HorizontalPodAutoscaler`** on CPU and, better, on a custom metric —
  `semcache_lookup_duration_seconds` p99 or queue depth
  ([observability.md](observability.md)). Note the interaction: scaling up adds
  pods with cold local indexes, so autoscaling and cache warming
  ([distributed.md](distributed.md)) have to be designed together or a traffic
  spike triggers a scale-up that temporarily *reduces* the hit rate.
- **`PodDisruptionBudget`** so a node drain cannot remove every replica at once.
- **`ServiceMonitor`** for the Prometheus Operator, plus provisioned Grafana
  dashboards as JSON in the chart.
- **`NetworkPolicy`** restricting egress to the storage backend and the upstream
  LLM provider only.
- **Resources:** the embedding model needs roughly 1-2 GB RSS with PyTorch (less
  with ONNX), and benefits from 2+ cores. Set requests and limits explicitly, and
  keep `OMP_NUM_THREADS` consistent with the CPU limit — a container limited to
  2 cores while torch believes it has 64 will thrash.
- **Anti-affinity** to spread replicas across nodes.
- CI runs `helm template` and `ct lint` on every change.

`values.yaml` exposes the choices that actually vary: storage backend and
connection, index type, embedding provider and model, threshold, capacity,
replica count, and resources.

### Health and readiness probes

The distinction matters more than it appears, and getting it backwards causes
outages.

```
GET /health/live    → 200 if the process is running. Nothing else.
GET /health/ready   → 200 if the process can serve traffic.
```

**Liveness must not check dependencies.** If Redis is down and the liveness probe
checks Redis, Kubernetes kills and restarts every pod — turning a dependency
outage into a cluster-wide crashloop, guaranteeing the pods are also unavailable
the moment Redis recovers. Restarting the process does not fix Redis. Liveness
answers exactly one question: is this process wedged and beyond recovery?

**Readiness checks what serving requires**: the embedding model is loaded, the
storage backend is reachable, the vector index is loaded, and warming has passed
its threshold. Readiness failure removes the pod from the Service without
killing it, so it can recover on its own. This is the probe that matters most
here, because model loading takes seconds — without it, Kubernetes routes traffic
to a pod that will block or 500 on its first request.

**`startupProbe`** covers slow initialization — model load plus index warm — with
a generous `failureThreshold * periodSeconds` budget. Its purpose is to let the
liveness probe stay strict *afterwards*: without a startup probe, the liveness
threshold has to be loose enough to accommodate a 60-second startup forever,
which means a genuinely wedged process takes 60 seconds to be detected.

**Graceful shutdown** completes the picture: on `SIGTERM`, fail readiness first,
sleep briefly in a `preStop` hook so endpoint deregistration propagates, stop
accepting new requests, drain in-flight ones, then flush the WAL or write a final
snapshot ([storage.md](storage.md)). `terminationGracePeriodSeconds` must exceed
the worst-case drain plus flush, or Kubernetes `SIGKILL`s mid-write.

### Configuration

`pydantic-settings` (`BaseSettings`), layering in precedence order: defaults in
code → YAML file → environment variables → CLI flags.

```yaml
# config.yaml
cache:
  threshold: 0.82
  max_entries: 100000
  default_ttl_seconds: 86400
storage:
  backend: redis
  redis:
    url: ${env:REDIS_URL}
index:
  type: hnsw
  hnsw: {m: 16, ef_construction: 200, ef_search: 50}
embedding:
  provider: sentence-transformers
  model: all-MiniLM-L6-v2
  normalize: true
```

Environment variables override with a `SEMCACHE_` prefix and `__` as the nesting
delimiter (`SEMCACHE_STORAGE__REDIS__URL`), which is what makes the same image
work unchanged across environments — the 12-factor property that matters.

Two rules worth enforcing:

- **Validate everything at startup and fail loudly.** A bad threshold or an
  unreachable backend should abort the boot with a clear message, not surface as
  a `KeyError` on the first production request. Pydantic gives this for free if
  the settings model is actually complete.
- **Secrets are referenced, never embedded.** `${env:REDIS_URL}` or a mounted
  file path — the config YAML lives in a ConfigMap and in version control, and
  neither is a place for credentials ([security.md](security.md)).

**Hot reload** for the genuinely tunable subset — threshold, TTL defaults,
`ef_search`, rate limits — via `SIGHUP` or an RBAC-guarded
`PATCH /admin/config`. Being explicit about what *cannot* be hot-reloaded is
equally important: the embedding model, vector dimension, and storage backend
all invalidate the existing index ([embeddings.md](embeddings.md)), so changing
them requires a restart and a migration, and the config layer should reject the
attempt rather than half-apply it.

### CI/CD

Build → test → scan (`trivy` for CVEs) → generate an SBOM (`syft`) → sign
(`cosign`) → push → deploy. Multi-arch images via `docker buildx` for amd64 and
arm64, since a growing share of both laptops and cloud instances are ARM.

## Why it matters

- **`uvicorn app.main:app` is not a deployment.** No restarts, no health
  signalling, no resource limits, no way to change a setting without editing
  source. The gap between "runs on my machine" and "runs unattended" is
  essentially this document.
- **Configuration-as-code is what makes every other document here real.** The
  pluggable backends in [storage.md](storage.md), the swappable indexes in
  [indexing.md](indexing.md), and the provider abstraction in
  [embeddings.md](embeddings.md) are only useful if selecting between them is a
  YAML change. Otherwise they are interfaces with one hardcoded implementation.
- **The container details are unusually load-bearing for this project.** Most
  Python services containerize the same way. This one carries a 2 GB
  ML-framework trap, a runtime model download that breaks air-gapped
  deployments, and a threading default that makes multi-worker deployments
  slower than single-worker. All three are invisible until they are painful.
- **Probes are where cache-specific behavior meets orchestration.** Slow model
  load and cache warming both live in the startup path, and getting liveness and
  readiness backwards converts a dependency blip into a crashloop.

## Tradeoffs

| Decision | In favor | Against |
| --- | --- | --- |
| Multi-stage build | Small runtime image; build tools excluded | More complex Dockerfile; layer caching needs care |
| CPU-only torch wheel | ~1.8 GB smaller image, much faster pulls | A separate build needed for GPU deployments |
| Baking model weights in | Fast cold starts; works air-gapped; no third-party startup dependency | Image grows ~90 MB; changing model means rebuilding |
| ONNX instead of torch ([embeddings.md](embeddings.md)) | Far smaller image, 2-4x faster CPU inference | An export step in the build; another artifact to version |
| `Deployment` over `StatefulSet` | Simple scaling, rolling updates, no PVCs | Local index state is lost on every restart, so warming matters more |
| Custom-metric HPA | Scales on what actually matters | Cold new pods dilute the hit rate exactly when load is peaking |
| Strict liveness / dependency-aware readiness | A backend outage degrades instead of crashlooping | Two endpoints and a real distinction people get wrong |
| YAML + env layering | One image across environments; 12-factor | Two places to look when a value is not what you expected |
| Hot reload | Tune the threshold without a restart | Config drifts from the committed source; needs auth and an audit trail |
| Pinned lockfile | Reproducible builds | Requires deliberate dependency updates |

**When the current design is right:** local development, where `uvicorn` with
`--reload` is faster and more pleasant than any container, and two module
constants are more legible than a settings hierarchy. The trigger for change is
the first time someone other than the author needs to run this.

---

**Related:** [storage.md](storage.md) (backend selection and shutdown flush) ·
[distributed.md](distributed.md) (warming interacts with readiness and
autoscaling) · [observability.md](observability.md) (ServiceMonitor, dashboards,
HPA metrics) · [security.md](security.md) (TLS termination and secret
management) · [embeddings.md](embeddings.md) (the model that makes the image
large)
