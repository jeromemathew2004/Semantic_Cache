# Interfaces and Client Integration

> Part of [Future Work](README.md). Design only — none of this is implemented.

## Current state

`app/main.py` exposes three endpoints: `PUT /cache` to store, `POST
/cache/lookup` to look up, and `GET /stats`. They are clean and well-shaped for
what they do, and using them requires the calling application to orchestrate the
whole dance itself:

```python
result = requests.post(f"{CACHE}/cache/lookup", json={"prompt": prompt}).json()
if result["hit"]:
    answer = result["response"]
else:
    answer = call_the_llm(prompt)
    requests.put(f"{CACHE}/cache", json={"prompt": prompt, "response": answer})
```

Every caller reimplements this. Every caller decides independently what to do
when the cache is down, whether to cache errors, and how to handle streaming
(currently: it cannot). And critically, **the cache cannot be adopted without
modifying application code** — which, for a piece of infrastructure whose entire
value proposition is "drop this in and save money," is the single largest
barrier to it ever being used.

There is also no client library and no streaming support. The stored value is a
bare `str`, which is a design constraint that surfaces sharply below.

## Production design

### OpenAI-compatible proxy mode

The highest-leverage interface change: implement `POST /v1/chat/completions`
matching OpenAI's request and response schema exactly. Adoption then becomes a
base-URL change.

```python
client = OpenAI(base_url="https://semcache.internal/v1", api_key=KEY)
# every existing call now goes through the cache, unchanged
```

That dialect is the de facto standard, so this single endpoint makes the cache
work with the OpenAI and Anthropic-compatible SDKs, LiteLLM, LangChain,
LlamaIndex, vLLM, Ollama, OpenRouter, Together, and most internal tooling
already built against them — including this project's sibling `mini-vllm`, which
is the natural first integration target.

**Deriving the cache key from a chat request** is where the real design work is,
and it is more subtle than hashing the prompt. A request carries a `messages`
array, a model, sampling parameters, tools, and a response format. The
recommended approach is a **two-part key**:

1. **An exact-match bucket ID** — a hash of everything that must match exactly:
   `model`, the system message, `tools` / `functions`, `response_format`,
   `temperature`, `top_p`, `seed`, and all prior turns of the conversation.
2. **A semantic match on the final user turn**, performed only *within* that
   bucket.

The reasoning: semantic similarity is the right comparison for the user's
question, and the wrong comparison for everything else. A request with
`temperature: 0` and one with `temperature: 1.5` sample from meaningfully
different distributions and should not share a cached response. Two different
system prompts produce different assistant behavior even for an identical
question. Conversation history changes what the final turn means — "what about
the second one?" is not cacheable across conversations at all. Folding all of
that into one embedding would blur exactly the distinctions that need to be
sharp.

**Cacheability rules**, applied before any lookup:

- `temperature > 0` means the caller asked for variety. Caching it returns the
  same sample every time. Default to not caching unless the caller opts in via
  `x-cache-control: allow-sampling`; document the reasoning clearly, because a
  large share of production traffic runs at nonzero temperature and blanket
  refusal would make the cache useless.
- `n > 1`, `logprobs`, and `stream_options.include_usage` requests need their
  full response shape preserved, not just the text.
- Tool-calling responses are cacheable, but the cached tool call will be executed
  again by the client — fine for a read-only tool, wrong for one with side
  effects. Default to not caching responses containing tool calls.
- Never cache non-2xx upstream responses, and never cache a response whose
  `finish_reason` is `length` or `content_filter` — a truncated answer replayed
  forever is a genuinely nasty bug.

**Miss handling:** proxy the request upstream to the real provider, stream the
response back to the client, and write to the cache on successful completion.
Provider credentials and routing become the proxy's concern
([security.md](security.md), [deployment.md](deployment.md)).

**Observability headers** on every response, so callers can see what happened
without reading the server's metrics:

```
x-cache: HIT | MISS | BYPASS | SHADOW
x-cache-similarity: 0.9127
x-cache-match-type: exact | semantic
x-cache-entry-age: 3412
x-cache-key: 8f3a...
```

And `x-cache-control` as the request-side counterpart, mirroring HTTP cache
semantics: `no-cache` (skip lookup, still store), `no-store` (do neither),
`only-if-cached` (return 504 on a miss rather than calling upstream — useful for
cost-capped batch jobs).

Round it out with `GET /v1/models` and `POST /v1/embeddings` passthrough so SDKs
that probe those endpoints do not break.

**Proxy versus wrapper — support both.** The proxy gives zero-code adoption and
catches every call site automatically, including ones in third-party libraries.
The explicit wrapper gives per-call control and makes caching visible in the
code rather than invisible in the network path, which some teams strongly
prefer. The existing `PUT /cache` and `POST /cache/lookup` endpoints already are
the wrapper mode; they should stay.

### Python client SDK

A thin, typed `httpx`-based package published to PyPI:

```python
from semcache import SemanticCache, AsyncSemanticCache

cache = SemanticCache(base_url=..., api_key=...)

# explicit
if (hit := cache.lookup(prompt)):
    return hit.response

# decorator
@cache.cached(ttl=3600, tags=["docs-v3"])
def ask(prompt: str) -> str:
    return call_llm(prompt)

# context managers for per-block policy
with cache.bypass():
    fresh = ask(prompt)
```

What makes it worth publishing rather than leaving people to use `requests`:
sync and async clients over one shared implementation; pydantic models shared
with the server so types cannot drift; retries with jittered exponential backoff
plus a circuit breaker; and — most importantly — **fail-open by default**. If
the cache is unreachable, the SDK should call the LLM and continue, not raise.
A cache that takes down the application when it fails is worse than no cache,
and getting this right once in a library is far better than hoping every caller
gets it right independently.

Generate the client from the OpenAPI schema FastAPI already produces
(`openapi.json` → `openapi-python-client`) to keep it honest, and version the
HTTP API (`/v1`) independently of the SDK so they can evolve separately.

### Streaming

The hardest piece, and the one most likely to be skipped and then urgently
needed, because virtually every user-facing LLM application streams.

**Capturing on a miss.** While proxying SSE chunks upstream to the client,
accumulate the deltas. On a clean `[DONE]`, assemble and store. The rules that
matter:

- Never cache a stream that errored, timed out, or was cancelled by the client
  mid-flight. A partial response stored as if complete will be replayed forever.
- Track `finish_reason` and only cache `stop` (and `tool_calls` if tool caching
  is enabled).
- Capture `usage` if the upstream provides it — the token counts are what the
  cost-savings metric in [observability.md](observability.md) needs at hit time.
- Do not buffer the whole response before forwarding. Forward each chunk as it
  arrives and accumulate in parallel, or streaming stops being streaming.

**Replaying on a hit.** The cache holds a complete string, but the client
requested `text/event-stream` and its parser expects OpenAI's chunk schema. Re-emit:
a first chunk with `delta: {"role": "assistant"}`, then content chunks, then a
final chunk with `finish_reason` and optional `usage`, then `data: [DONE]`. Each
framed as a `chat.completion.chunk` object with a consistent `id` and `created`.

The interesting question is **pacing**. Emitting everything instantly is fastest
and is what a cache should do. But some UIs animate on chunk arrival and look
broken when a full response lands in one frame, and an instantaneous response is
an obvious tell that a cached answer was served. Optional artificial pacing
(`stream_pacing: instant | natural`) covers this; **instant should be the
default**, since pretending to be slow discards the benefit you are paying for.

Re-chunking can be naive (fixed character or token counts) unless chunk
boundaries were stored at capture time. Storing boundaries costs a little space
and gives byte-identical replay; for most uses, fixed-size re-chunking is
indistinguishable.

**The storage implication is the important one.** The cached value stops being a
bare `str` and becomes a structured record:

```python
@dataclass
class CachedCompletion:
    text: str
    finish_reason: str
    usage: TokenUsage              # for the cost metric
    model: str                     # what actually produced it
    tool_calls: list | None
    chunk_boundaries: list[int] | None
```

That change reaches into [storage.md](storage.md)'s schema and every backend
serializer, which is a good argument for the entry value being an opaque
serializable object from the start rather than a string that later has to grow.

## Why it matters

- **Integration cost decides whether infrastructure gets adopted.** A team
  weighing a 30% LLM cost reduction against modifying every call site will often
  decline. The same team will change a base URL in an afternoon. Proxy mode is
  not a convenience feature; it is the difference between a project that gets
  used and one that gets bookmarked.
- **Streaming is table stakes, and retrofitting it is expensive.** It changes the
  stored value's shape, which touches storage, serialization, and every backend.
  Knowing this early is worth more than implementing it early.
- **Fail-open belongs in a library, not in a README.** The single most damaging
  bug a cache can cause is taking down the service it was meant to speed up.
  Centralizing that behavior in a published SDK is how it stays correct.
- **Response headers turn a black box into something debuggable.** `x-cache: HIT`
  with a similarity score lets an application developer diagnose a surprising
  answer without access to the cache's dashboards.

## Tradeoffs

| Decision | In favor | Against |
| --- | --- | --- |
| OpenAI-compatible proxy | Zero application changes; works with the entire existing ecosystem | Must track a schema you do not control; becomes a hard dependency in the request path; credential handling moves into the cache |
| Keeping the explicit wrapper API | Per-call control; caching visible in code; simpler to reason about | Two surfaces to maintain and document |
| Bucket ID + semantic match on the last turn | Correctly separates "same question" from "same configuration" | More complex than one hash; conversation history makes multi-turn largely uncacheable |
| Not caching `temperature > 0` by default | Honest: the caller explicitly asked for variety | Excludes a large share of real traffic; needs a clear opt-in or the cache looks broken |
| Fail-open SDK | A cache outage degrades performance, never availability | Silently hides that the cache is down unless metrics are watched |
| Streaming capture and replay | Matches how LLM applications are actually built | Partial-stream handling is delicate; forces a structured stored value; re-chunking is approximate |
| Instant replay by default | Delivers the latency benefit you are paying for | Reveals cache hits by timing; some UIs animate poorly |
| Published SDK | Correct retry, backoff, and fail-open once, for everyone | A package to version, release, and support |

**When the current design is right:** a single application you control, with one
integration point and no streaming. Two endpoints and `requests` is the correct
amount of machinery there, and the current API is genuinely well-shaped for it.

---

**Related:** [observability.md](observability.md) (headers and token usage feed
the metrics) · [lifecycle.md](lifecycle.md) (`x-cache-control`, TTL, and the
feedback endpoint) · [storage.md](storage.md) (streaming forces a structured
value) · [security.md](security.md) (the proxy holds upstream provider
credentials)
