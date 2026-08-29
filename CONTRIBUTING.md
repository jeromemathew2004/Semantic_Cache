# Contributing

This project is built around three small protocols — `StorageBackend`,
`EmbeddingProvider` and `LLMProvider` — so that swapping any of them out means
writing one class, not restructuring anything. This document is about how to do
that.

The design reasoning behind every choice mentioned here lives in
[`docs/decisions.md`](docs/decisions.md); what each file does is in
[`docs/architecture.md`](docs/architecture.md).

---

## Getting set up

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows;  source .venv/bin/activate elsewhere
pip install -r requirements.txt
```

The first run downloads the embedding model (~90 MB).

## Running the tests

```bash
pytest                              # 100 tests; no database, no Ollama needed
```

The storage conformance suite is parameterised over backends, so 25 more run
when a database is available:

```bash
# start one (host 5433, because 5432 is usually taken)
docker run -d --name semcache-pg \
  -e POSTGRES_PASSWORD=semcache -e POSTGRES_DB=semcache \
  -p 5433:5432 pgvector/pgvector:pg16

SEMCACHE_TEST_POSTGRES_DSN=postgresql://postgres:semcache@localhost:5433/semcache pytest
```

Or run the whole stack: `docker compose up --build`.

Two things worth knowing about the suite:

- Tests **skip** the Postgres backend when no DSN is set, but **fail** when
  `CI` is also set. A silent skip reads like a pass, and CI is exactly where
  nobody looks closely at a green run.
- Latency assertions check counts and routing, never wall-clock thresholds. A
  test asserting "this takes under 1 ms" passes locally and fails on a loaded
  machine for reasons unrelated to your change.

---

## Adding a `StorageBackend`

This is the best-supported extension point, because the contract is executable.

### 1. Read the contract

[`app/storage.py`](app/storage.py) defines the protocol, and `InMemoryBackend`
in the same file is the reference implementation — start by reading it, it is
about 50 lines.

| method | must do |
| --- | --- |
| `get(key)` | return the entry, or `None` |
| `put(key, entry)` | insert or overwrite, **and** mark the key most-recently-used |
| `touch(key)` | mark most-recently-used; **raise `KeyError`** if absent |
| `evict_oldest()` | remove and return the LRU key; `None` when empty |
| `search(vector)` | return the nearest `SearchHit`, or `None` when empty |
| `items()` | every entry, **oldest first** |
| `restore(entries)` | replace all contents, treating the given order as recency order |
| `clear()` | remove everything |
| `__len__`, `__contains__`, `__getitem__` | mapping access; `__getitem__` raises `KeyError` |

It is **synchronous** on purpose. `psycopg` and `redis-py` both ship capable
sync clients, and FastAPI runs sync handlers in a threadpool, so a blocking call
doesn't stall the event loop. Don't make your methods coroutines.

### 2. Write the class

Put it in **its own module** if it brings a dependency that not every
deployment needs — `app/postgres.py` exists separately from `app/storage.py` for
exactly that reason. `app/storage.py` is imported on every run, and adding
`psycopg` to it would make every user who never touches Postgres pay for the
import. The project learned this twice; see the `app/similarity.py` entry in
`docs/decisions.md` for the first time.

### 3. Wire it into the conformance suite — one line

```python
# tests/test_storage.py
BACKENDS = [_in_memory, _postgres, _your_backend]
```

Now 25 tests run against your implementation. **This is the main reason the
extension point is safe to use.** If your backend needs a service, follow the
`_postgres` pattern: skip when unconfigured, fail under `CI`.

### 4. Wire it into configuration

Two small edits in [`app/config.py`](app/config.py):

```python
BackendName = Literal["memory", "postgres", "yours"]

def build_backend(settings):
    if settings.backend == "yours":
        from app.yours import YourBackend   # import INSIDE the branch
        return YourBackend(...)
```

The import goes inside the branch so an optional dependency never loads for
users who didn't select it. There's a test asserting `psycopg` stays out of
`sys.modules` for the default backend — add the equivalent for yours.

One surprise worth knowing, found by actually following these steps: **your
backend gets snapshotting disabled by default.** `Settings.effective_snapshot_path`
returns the JSON path only when `backend == "memory"`, and `None` otherwise —
the reasoning was that Postgres is already durable, but the check is written
against the *name* rather than against any notion of durability. If your backend
is volatile and wants snapshot persistence, extend that property too, or
`SEMCACHE_SNAPSHOT_PATH` will be the only way to turn it on.

### The four things that actually caught out the Postgres backend

These are not hypothetical. Every one was a real divergence found while writing
`PostgresBackend`, and the conformance tests are what surfaced them.

**`touch()` on a missing key must raise.** An SQL `UPDATE` matching zero rows is
perfectly legal and silently does nothing. `PostgresBackend` has to check
`cur.rowcount == 0` explicitly.

**`search()` breaks ties toward the older entry.** `ORDER BY embedding <=> %s
LIMIT 1` makes no promise about ties and may return a different row between
runs. The fix was a secondary sort on recency. If your backend delegates search
to something else, check what it does with equal distances.

**Recency needs a monotonic counter, not a timestamp.** The obvious
`last_used_at timestamptz DEFAULT now()` is wrong: `now()` returns *transaction*
start time, so several writes in one transaction tie, and clock resolution can
tie across them too. `PostgresBackend` uses a dedicated sequence. `bigserial`
also fails, because it only advances on insert while `touch()` must bump an
existing row.

**`search()` must not apply a threshold.** Return the nearest entry whatever its
score. `Cache` compares against the threshold itself, and it reports the best
similarity *even on a miss* so callers can see how close the nearest entry was.
A backend that filtered internally would throw that away.

---

## Adding an `EmbeddingProvider`

[`app/embeddings.py`](app/embeddings.py) defines the protocol: a `name`
attribute and `embed(text) -> np.ndarray`. That's all `Cache` depends on.

There is already a nine-line worked example that isn't
`SentenceTransformerEmbedder`: `MemoizingEmbedder` in
[`benchmarks/run_benchmark.py`](benchmarks/run_benchmark.py) wraps another
provider and caches vectors by text. It is injected through the existing
`Cache(embedder=...)` parameter with no change to `app/`, which is what the
protocol is for.

```python
class YourProvider:
    def __init__(self, ...):
        self.name = "your-model-id"      # identity, not just a label

    def embed(self, text: str) -> np.ndarray:
        ...
```

### The thing to be careful about

**Vectors from different models are not comparable — and mixing them fails
silently.** Cosine similarity between an `all-MiniLM-L6-v2` vector and a
`bge-small-en-v1.5` vector returns a perfectly plausible number in `[-1, 1]`
that means nothing. Both are 384-dimensional, so no dimension check fires,
nothing raises, and no test fails. The cache just starts returning confidently
scored wrong answers.

This is why `name` exists. Snapshots record the model that produced their
vectors and `Cache.load_snapshot` refuses a file written by a different one. If
you add a provider, make `name` genuinely identify the model — including any
variant or revision that changes the output.

Two knock-on effects if your model's dimension differs from 384:

- `SEMCACHE_POSTGRES_DIMENSION` must match; pgvector fixes width in the column
  type, so an existing table needs migrating rather than reconfiguring.
- Existing snapshots become unloadable, which is correct — see the
  re-embedding strategies in
  [`docs/future-work/embeddings.md`](docs/future-work/embeddings.md).

Also worth knowing: some models are *asymmetric* and want different prefixes for
queries and stored text (E5's `"query: "` / `"passage: "`, Cohere's
`input_type`). The current protocol has nowhere to express that. Adding it is a
real change to the interface, not a detail to paper over inside your class.

---

## Adding an `LLMProvider`

[`app/llm.py`](app/llm.py) defines `name` plus `call(prompt) -> str`. Nothing in
it is Ollama-specific — no host, no endpoint path, no streaming flag — so an
OpenAI or Anthropic provider is a new class and nothing else:

```python
class YourProvider:
    def __init__(self, model=None, ...):
        self.name = model or os.getenv("SEMCACHE_LLM_MODEL") or DEFAULT

    def call(self, prompt: str) -> str:
        ...
```

Conventions to follow:

- **Configuration resolves constructor argument → environment variable →
  module default.** That ordering is what lets
  `SEMCACHE_LLM_MODEL=llama3.2:3b python examples/live_demo.py` switch models
  with no code change.
- **Raise `LLMError`, not a provider-specific exception.** A caller handling
  "the LLM didn't answer" shouldn't have to change its `except` clause when the
  provider is swapped. Translate connection, timeout and HTTP errors into it,
  with actionable messages — `OllamaProvider`'s connection failure says "Is it
  running?" because that is overwhelmingly the common case.
- **Accept an injectable client** so tests can use a stub. `tests/test_llm.py`
  passes an `httpx.MockTransport` and exercises the real request-building and
  error-handling code with no network, which is why that suite passes on a
  machine with no Ollama installed.
- **Don't add a module-level singleton.** `app/embeddings.py` caches its
  embedder because loading weights costs seconds; a provider that just holds an
  HTTP client gains nothing and would freeze the resolved model name at first
  construction, silently ignoring a later environment change.

The known limitation, if you're wondering where to put things: `call()` takes a
bare prompt and returns a bare string, so temperature, system prompts, token
usage and streaming have nowhere to go. Adding them is a genuine breaking change
to the signature — worth discussing before working around it.

---

## Project conventions

**Update the docs in the same change.** This project treats them as part of the
work, not as a follow-up:

| file | when |
| --- | --- |
| [`docs/build-log.md`](docs/build-log.md) | a dated entry: what, why, what you learned |
| [`docs/decisions.md`](docs/decisions.md) | any tradeoff, including the option you rejected and why |
| [`docs/architecture.md`](docs/architecture.md) | any file added, removed, or meaningfully changed — rewrite the section, don't append a note |

`docs/decisions.md` is the most useful of the three to read before proposing a
change: a surprising amount of what looks arbitrary is recorded there with the
alternative that was rejected.

**Tests are expected**, and prefer real inputs to mocks where it changes what
the test proves — the paraphrase tests use genuine `sentence-transformers`
vectors, because a test asserting "these two prompts score above the threshold"
means something while a test asserting "a mock returned what I told it to"
doesn't.

**New dependencies need a reason.** The project runs on six direct runtime
dependencies. If yours is optional, keep it out of the import path for people
who don't use it (see the `build_backend` pattern above).

**Measure claims.** Where this project states a number — 83.2% hit rate, 326x
speedup, 2.34 GB image — it came from something in the repository that produced
it. `benchmarks/run_benchmark.py` and `examples/live_demo.py` exist so those
figures can be reproduced rather than trusted.
