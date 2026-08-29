"""Talking to OpenAI's chat completions API.

The second `LLMProvider` implementation, and the one that shows the
protocol in `app/llm.py` is actually provider-agnostic: this file adds a
hosted API behind the cache without changing a line anywhere else.

**Written with `httpx`, not the `openai` SDK.** The SDK gives retries,
streaming, typed errors and much else this file uses none of; the request
is one POST with a bearer token, and `httpx` is already a dependency
because `OllamaProvider` uses it. A seventh dependency for one HTTP call
is not a trade this project makes — see `docs/decisions.md`.

**The live call in `examples/openai_demo.py` has never been run.** There
is no API key on the development machine, so the request-building and
error-handling below are exercised against `httpx.MockTransport` in
`tests/test_openai.py` and nothing has ever verified them against the
real service. That catches a malformed body or a mishandled 401; it
cannot catch a wrong assumption about what OpenAI actually returns.
"""

import os
from typing import Any

import httpx

from app.llm import LLMError

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT_S = 60.0


class OpenAIProvider:
    """Calls OpenAI's chat completions endpoint.

    Configuration resolves highest-priority-first — constructor argument,
    then environment variable, then module default — the same ordering
    `OllamaProvider` uses, so `SEMCACHE_OPENAI_MODEL=gpt-4o` switches
    models with no code change.

    ``base_url`` is configurable because the same request shape is spoken
    by Azure OpenAI, Together, Groq, vLLM and Ollama's own compatibility
    endpoint. Pointing this class at one of those is usually all it takes,
    which is a decent argument that the protocol boundary is in the right
    place.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = model or os.getenv("SEMCACHE_OPENAI_MODEL") or DEFAULT_MODEL
        base_url = (
            base_url or os.getenv("SEMCACHE_OPENAI_BASE_URL") or DEFAULT_BASE_URL
        )
        self.base_url = base_url.rstrip("/")
        self.timeout = DEFAULT_TIMEOUT_S if timeout is None else timeout

        # Read at call time rather than stored, so a key rotated in the
        # environment takes effect without rebuilding the provider — and so
        # constructing one without a key is not itself an error. The failure
        # belongs at the call, where the message can say what to do.
        self._api_key = api_key

        # Injectable so tests can supply an httpx.MockTransport and exercise
        # request/response handling without a network or an API key.
        self._client = client or httpx.Client(timeout=self.timeout)

    @property
    def _key(self) -> str:
        key = self._api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise LLMError(
                "No OpenAI API key. Set OPENAI_API_KEY, or pass "
                "OpenAIProvider(api_key=...)."
            )
        return key

    def call(self, prompt: str) -> str:
        try:
            response = self._client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._key}"},
                json={
                    "model": self.name,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise LLMError(f"Could not reach OpenAI at {self.base_url}.") from exc
        except httpx.TimeoutException as exc:
            raise LLMError(
                f"OpenAI did not respond within {self.timeout}s for model "
                f"{self.name!r}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(_status_message(exc)) from exc

        return _extract_text(response.json())


def _status_message(exc: httpx.HTTPStatusError) -> str:
    """Turn an HTTP error into something actionable.

    The status code alone is not much use to someone whose script just
    stopped, and 401/429 are overwhelmingly the two that happen. OpenAI puts
    a human-readable reason in ``error.message``, so surface it.
    """
    code = exc.response.status_code
    try:
        detail = exc.response.json()["error"]["message"]
    except Exception:  # noqa: BLE001 - error bodies are not guaranteed JSON
        detail = exc.response.text.strip()[:200]

    if code == 401:
        return f"OpenAI rejected the API key (401): {detail}"
    if code == 429:
        # Quota exhausted and rate limited are both 429 but need different
        # actions from the reader, and only the message distinguishes them.
        return f"OpenAI returned 429 (rate limit or quota): {detail}"
    return f"OpenAI returned HTTP {code} for model {exc.request.url}: {detail}"


def _extract_text(payload: Any) -> str:
    """Pull the completion text out of the response.

    Defensive because the whole point of the cache is that a wrong answer
    is stored and served again: a `KeyError` from a shape change would be
    better than silently caching ``None``.
    """
    try:
        message = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Unexpected response shape from OpenAI: {payload!r}") from exc

    content = message.get("content")
    if not isinstance(content, str) or not content:
        # A refusal or a tool call arrives with content null. Caching an
        # empty string under the prompt would poison the cache for every
        # later paraphrase of it.
        raise LLMError(
            f"OpenAI returned no text content (finish_reason="
            f"{payload['choices'][0].get('finish_reason')!r})."
        )
    return content
