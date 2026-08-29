# Examples

Three scripts, three different things to see. Each needs something
different to run, which is the main thing to know before starting.

| script | shows | needs | verified |
| --- | --- | --- | --- |
| [`live_demo.py`](live_demo.py) | a miss vs. a hit against a real model | Ollama running | ✅ 326x / 1021x measured |
| [`postgres_demo.py`](postgres_demo.py) | the cache **outliving the process** | Ollama + Postgres | ✅ run 2 answers from run 1's rows |
| [`openai_demo.py`](openai_demo.py) | the cache in front of a hosted API | an OpenAI API key | ❌ never run — see below |

## `live_demo.py`

The basic claim, end to end: ask something, then ask it again in
different words and watch the second one not reach the model.

```bash
ollama serve
ollama pull llama3.2:1b
python examples/live_demo.py
SEMCACHE_LLM_MODEL=llama3.2:3b python examples/live_demo.py   # bigger gap
```

Measured: **326x** on `llama3.2:1b`, **1021x** on `3b`. The bigger model is
slower to call and no slower to cache, so the ratio grows — which is the
shape you want, since the models worth caching are the expensive ones.

## `postgres_demo.py`

`live_demo.py` shows a hit *within* one run. This shows the thing that
actually justifies a database backend: **stop the process and the cache
is still there.**

```bash
docker compose up -d db
python examples/postgres_demo.py --reset   # populates, calls the model
python examples/postgres_demo.py           # serves from run 1's rows
```

Run 2 makes **no model call at all** — the first prompt is an exact hit,
the paraphrase is a semantic hit at 0.9287, and both come from rows a
previous process wrote. The in-memory backend cannot do this; its JSON
snapshot comes closest but is written on graceful shutdown only.

## `openai_demo.py`

**This one has never been run.** There is no OpenAI API key on the
development machine, so `OpenAIProvider` is verified only against a stub
transport in [`tests/test_openai.py`](../tests/test_openai.py) — 14 tests
covering the request shape, the auth header, 401/429/timeout handling, and
malformed responses. What that *cannot* cover is a wrong assumption about
what the live API returns.

So it may not work first time. If it doesn't, that is why, and
[`docs/build-log.md`](../docs/build-log.md) says so too rather than
implying it was tested.

```bash
export OPENAI_API_KEY=sk-...
python examples/openai_demo.py
```

With no key it stops with an actionable message rather than a traceback,
which *is* verified.
