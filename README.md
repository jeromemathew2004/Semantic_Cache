# Semantic Cache

A prompt cache for LLM inference that matches on **meaning**, not string equality.
Ask "Why do we dream when we sleep?", then ask "What is the reason humans dream
during sleep?" — the second one never reaches the model.

Built as a learning project: every design decision is written down, and every
number below was measured by code in this repository rather than estimated.

---

## Measured results

**Against a live model** (`examples/live_demo.py`, local Ollama, one prompt then
one paraphrase):

| model | miss — real LLM call | hit — served from cache | speedup |
| --- | --- | --- | --- |
| `llama3.2:1b` | 6,965.7 ms | 21.4 ms | **326x** |
| `llama3.2:3b` | 24,860.5 ms | 24.4 ms | **1021x** |

**Against a curated workload** (`benchmarks/run_benchmark.py`, 500 requests over
25 paraphrase clusters plus 42 distinct prompts, Zipf-skewed arrival order):

```
exact hit    334  (66.8%)        hit rate            83.2%
semantic hit  82  (16.4%)        LLM calls  84  vs  500 baseline
miss          84  (16.8%)        calls avoided      416  (83.2%)

false positives   5  (1.2% of hits)
```

**Latency by path** — the two-tier design is the whole reason for the gap:

| path | mean | what it does |
| --- | --- | --- |
| exact hit | **0.003 ms** | one dict lookup; no embedding, no scan |
| semantic hit | 18.690 ms | embed the query, cosine-scan every entry |
| miss | 18.499 ms | same work, no match found |

Two thirds of traffic takes the microsecond path. Read those numbers with the
caveats in [What this is not](#what-this-is-not) — particularly that the local
model is slower than a cloud endpoint, which flatters the speedup ratio.

---

## Quickstart

**The whole stack, including a pgvector database:**

```bash
docker compose up --build          # ~7 min the first time, ~12s after
curl -X PUT http://localhost:8000/cache   -H 'content-type: application/json'   -d '{"prompt": "Why do we dream when we sleep?", "response": "Memory consolidation."}'

curl -X POST http://localhost:8000/cache/lookup   -H 'content-type: application/json'   -d '{"prompt": "What is the reason humans dream during sleep?"}'
# {"hit":true,"match_type":"semantic","similarity":0.9287,...}
```

That runs the Postgres + pgvector backend with the schema and HNSW index created
on first connection. The image is ~2.3 GB — CPU-only torch and a baked-in
embedding model are most of it.

**Or locally, in-memory:**

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

The first run downloads the embedding model (`all-MiniLM-L6-v2`, ~90 MB).

**Run the service:**

```bash
uvicorn app.main:app --reload
# interactive API docs at http://localhost:8000/docs
```

```bash
curl -X PUT http://localhost:8000/cache \
  -H 'content-type: application/json' \
  -d '{"prompt": "What is the capital of France?", "response": "Paris"}'

curl -X POST http://localhost:8000/cache/lookup \
  -H 'content-type: application/json' \
  -d '{"prompt": "What'\''s the capital city of France?"}'
# {"hit":true,"response":"Paris","match_type":"semantic","similarity":0.9567}
```

**See it against a real LLM** — requires [Ollama](https://ollama.com) running
with `llama3.2:1b` pulled:

```bash
python examples/live_demo.py
SEMCACHE_LLM_MODEL=llama3.2:3b python examples/live_demo.py   # bigger gap
```

**See it survive a restart** — the point of the Postgres backend:

```bash
docker compose up -d db
python examples/postgres_demo.py --reset   # populates, calls the model
python examples/postgres_demo.py           # zero model calls, fromows from run 1
```

**See it in front of OpenAI** — needs an API key. This is the one
script never run here (no key on the development machine); it is
verified only against a stub transport. See
[`examples/README.md`](examples/README.md).

```bash
export OPENAI_API_KEY=sk-...
python examples/openai_demo.py
```

---

## Using it from Python

The API above is what a proxy or another service calls. From Python, the
pattern is five lines — look up, and on a miss call your model and store
the answer:

```python
from app.cache import Cache

cache = Cache()

def ask(prompt: str) -> str:
    result = cache.lookup(prompt)
    if result.hit:
        return result.response          # ~0.003 ms exact, ~18.7 ms semantic

    response = your_llm.call(prompt)  # only reached on a miss
    cache.put(prompt, response)
    return response
```

That is the whole integration. `cache.lookup()` never calls the model
itself — it returns a miss and leaves the call to you — so the cache
never needs your API key, your prompt format, or your streaming
setup, and swapping models is a change to `ask()` rather than to
the cache.

The trade is that every call site does those explicitly. The
alternative — an OpenAI-compatible proxy you point your existing
client at, with zero code change — is the more attractive shape and
is not built. See
[`docs/future-work/interfaces.md`](docs/future-work/interfaces.md).

`examples/live_demo.py` and `examples/postgres_demo.py` are this
pattern against a real model.

---

**Run the benchmark** (~7 seconds, no network, no API key):

```bash
python benchmarks/run_benchmark.py
```

**Run the tests** (114 of them; none require Ollama, OpenAI or Postgres):

```bash
pytest
```

With a Postgres DSN set, 25 more run — the storage conformance suite is
parameterised over both backends:

```bash
SEMCACHE_TEST_POSTGRES_DSN=postgresql://postgres:pw@localhost:5433/semcache pytest
```

CI (`.github/workflows/ci.yml`) runs the full 125 on every pull request, with a
pgvector service container. It is configured to *fail* rather than skip if that
container is missing, so database coverage can't silently disappear.

---

## How it works

```
lookup(prompt)
  │
  ├─ exact string in the dict? ──yes──▶ HIT (exact)      ~0.003 ms
  │                                     no embedding, no scan
  no
  │
  ├─ embed the prompt, cosine-similarity against every stored vector
  │
  ├─ best score >= threshold? ──yes──▶ HIT (semantic)    ~18.7 ms
  │
  no
  ▼
 MISS ──▶ caller invokes the LLM, then put()s the answer
```

The exact-match fast path isn't needed for correctness — a brute-force scan would
find an identical prompt anyway, since its similarity with itself is 1.0. It
exists to skip the embedding call and the O(n) scan entirely for repeated
prompts, which measured out at roughly **6,000x** cheaper.

Storage sits behind a `StorageBackend` interface, so the same matching logic can
run over an in-process store or a database. The default `InMemoryBackend` holds
entries in an `OrderedDict` that doubles as the LRU recency tracker.
Both exact *and* semantic hits refresh recency — an entry hit constantly through
paraphrases but never by its literal string would otherwise look cold and get
evicted, which would defeat the point of having semantic matching at all.

On shutdown the cache writes a JSON snapshot and reloads it on startup. The
snapshot records which embedding model produced its vectors and refuses to load
under a different one, because vectors from two different models produce
plausible-looking similarity scores that mean nothing.

---

## API

| method | path | purpose |
| --- | --- | --- |
| `PUT` | `/cache` | store a prompt → response pair |
| `POST` | `/cache/lookup` | look up a prompt |
| `GET` | `/stats` | counters, hit rate, latency by path |

`POST /cache/lookup` returns how the match was made, not just the answer:

```json
{ "hit": true, "response": "Paris", "match_type": "semantic", "similarity": 0.9567 }
```

`match_type` is `"exact"`, `"semantic"`, or `null` on a miss. `similarity` is
reported **even on a miss** — the best score found — so you can see how close the
nearest entry was.

`GET /stats`:

```json
{
  "size": 1, "max_size": 1000,
  "hits": 2, "misses": 1, "hit_rate": 0.667, "evictions": 0,
  "latency": {
    "overall":  { "count": 3, "mean_ms": 6.175 },
    "exact":    { "count": 2, "mean_ms": 0.003 },
    "semantic": { "count": 0, "mean_ms": null },
    "miss":     { "count": 1, "mean_ms": 18.499 }
  }
}
```

Latency is bucketed by outcome rather than averaged, because the exact and
semantic paths differ by three orders of magnitude — a single blended mean moves
when your *traffic mix* changes rather than when the cache does.

---

## Configuration

Everything is set through `SEMCACHE_*` environment variables or a `.env` file
(copy [`.env.example`](.env.example)). Real environment variables win over the
file. With none of them set, the service behaves exactly as it did before
configuration existed.

| variable | default | notes |
| --- | --- | --- |
| `SEMCACHE_BACKEND` | `memory` | `memory` or `postgres` |
| `SEMCACHE_THRESHOLD` | `0.8` | 0.0–1.0 |
| `SEMCACHE_MAX_SIZE` | `1000` | entries, not bytes |
| `SEMCACHE_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | |
| `SEMCACHE_SNAPSHOT_PATH` | `cache_snapshot.json` | off by default for `postgres` |
| `SEMCACHE_POSTGRES_DSN` | — | required when backend is `postgres` |
| `SEMCACHE_POSTGRES_TABLE` | `cache_entries` | |
| `SEMCACHE_POSTGRES_DIMENSION` | `384` | must match the embedding model |
| `SEMCACHE_LLM_MODEL` | `llama3.2:1b` | used by the demo, not the service |
| `SEMCACHE_LLM_HOST` | `http://localhost:11434` | |

So running against Postgres is no code change at all:

```bash
SEMCACHE_BACKEND=postgres SEMCACHE_POSTGRES_DSN=postgresql://postgres:pw@localhost:5433/semcache uvicorn app.main:app
```

`python -m app.config` prints the resolved configuration, with the DSN password
redacted. Invalid settings — a threshold above 1, `backend=postgres` with no
DSN — fail at startup with a readable message rather than on the first request.

Constructing the library classes directly (`Cache(threshold=...)`,
`OllamaProvider(model=...)`) still works and still takes precedence; the
settings layer is for deployments.

---

## Project layout

```
app/
  cache.py         matching logic, LRU eviction, stats, JSON persistence
  storage.py       StorageBackend protocol + InMemoryBackend implementation
  postgres.py      PostgresBackend — Postgres + pgvector, HNSW index
  config.py        SEMCACHE_* settings + the cache factory
Dockerfile         CPU-only torch, model baked in (~2.3 GB)
docker-compose.yml api + pgvector Postgres, `docker compose up`
  similarity.py    cosine_similarity — the vector comparison, numpy only
  embeddings.py    EmbeddingProvider protocol + sentence-transformers implementation
  llm.py           LLMProvider protocol + Ollama implementation
  openai.py        OpenAI implementation of the same protocol
  main.py          FastAPI app: three endpoints, snapshot on startup/shutdown
benchmarks/
  workload.py      25 curated paraphrase clusters + 42 distinct prompts
  run_benchmark.py hit rate, precision, latency, threshold sweep
examples/
  live_demo.py     miss vs hit against a real Ollama model
  postgres_demo.py  the cache outliving the process that filled it
  openai_demo.py    the cache in front of a hosted API
tests/             114 tests, +25 more when a Postgres DSN is set
docs/              see below
LICENSE            MIT
```

`StorageBackend`, `EmbeddingProvider` and `LLMProvider` are `typing.Protocol`s
naming only what the project actually depends on. None of them mentions a
vendor, so swapping in a database-backed store, a different embedding model, or
an OpenAI/Anthropic provider is one new class rather than a restructure.

---

## Docs

| file | what's in it |
| --- | --- |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | how to add a storage backend, embedding provider, or LLM provider |
| [`docs/architecture.md`](docs/architecture.md) | every Python file: purpose, key functions, how they connect, what's non-obvious |
| [`docs/decisions.md`](docs/decisions.md) | every design tradeoff, including the ones rejected and why |
| [`docs/build-log.md`](docs/build-log.md) | dated entry per increment: what, why, what I learned |
| [`docs/future-work/`](docs/future-work/) | design notes for a production version — pluggable storage, HNSW/IVF indexing, sharding, observability, security, deployment. **Not implemented.** |
| [`LICENSE`](LICENSE) | MIT |

---

## What this is not

This is a v1 built to be understood, not deployed. The limits are deliberate and
documented rather than discovered later:

- **In memory by default.** Two uvicorn workers means two independent caches,
  each holding a fraction of the entries and each with its own copy of the
  embedding model, so horizontal scaling makes the hit rate *worse*. The
  Postgres backend fixes the sharing problem — workers pointed at one database
  see one cache — but nothing wires it into the FastAPI app yet, so that is a
  library-level capability rather than a deployment story.
- **Brute-force O(n) search in the default backend.** Fine at the default
  1,000-entry capacity — the scan is a fraction of the embedding call it already
  has to make — and the wrong choice somewhere around 50k–100k entries. The
  Postgres backend has a real HNSW index, at the cost of being *approximate*:
  at scale it may not return the true nearest neighbour, and no test currently
  reaches a scale where that shows up.
- **The 0.8 threshold is not tuned against real traffic.** The benchmark's
  threshold sweep found 0.70 strictly better on this workload (same false
  positives, 2–3 points more hit rate, reproducible across seeds). It hasn't
  been adopted, because ~100 prompts I wrote myself is a weak basis for the
  change — replacing a guess with a better guess isn't progress.
- **The benchmark's workload is my own prose.** Real paraphrase distributions
  will differ. The relative comparisons hold up better than the absolute hit
  rate.
- **Persistence is a snapshot on graceful shutdown.** A `SIGKILL`, an OOM kill,
  or a crash loses everything since startup.
- **No auth, no rate limiting, no TLS, no multi-tenancy.** Anyone who can reach
  the port can read and write the entire cache — and that cache is a searchable
  archive of every prompt anyone has asked.
- **A semantic cache can be wrong**, unlike an exact-match one. It decides two
  different questions are close enough, and that decision has a false-positive
  rate — measured at 1.2% of hits here. Worse, a false positive is
  self-perpetuating: the wrong answer is served, so the correct entry never gets
  created, and the error repeats.

[`docs/future-work/`](docs/future-work/) works through what fixing each of these
would actually involve.
