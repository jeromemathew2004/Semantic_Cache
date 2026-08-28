"""Talking to a real LLM.

Deliberately shaped like `app/embeddings.py`: a `Protocol` describing the
contract the rest of the project depends on, plus one concrete implementation.
The protocol mentions nothing Ollama-specific — no host, no endpoint path, no
streaming flag, no model-pull semantics — which is what makes an OpenAI or
Anthropic provider a new class here rather than a change anywhere else.
"""

import os
from typing import Protocol

import httpx

DEFAULT_MODEL = "llama3.2:1b"
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_TIMEOUT_S = 120.0


class LLMProvider(Protocol):
    """Anything that turns a prompt into a completion.

    ``name`` identifies the model that produced a response — needed so callers
    can report which model ran (the demo prints it, and it's what a future cost
    metric would key off). Same role as `EmbeddingProvider.name`.
    """

    name: str

    def call(self, prompt: str) -> str: ...


class LLMError(RuntimeError):
    """Raised when a provider can't produce a completion. Deliberately not
    provider-specific: callers shouldn't have to catch `OllamaSomething` to
    handle 'the LLM didn't answer'."""


class OllamaProvider:
    """Calls a locally-running Ollama server.

    Configuration resolves highest-priority-first: constructor argument, then
    environment variable, then module default. That ordering is what lets the
    same script run against a different model with no code change —
    ``SEMCACHE_LLM_MODEL=llama3.2:3b python examples/live_demo.py``.
    """

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout: float | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = model or os.getenv("SEMCACHE_LLM_MODEL") or DEFAULT_MODEL
        host = host or os.getenv("SEMCACHE_LLM_HOST") or DEFAULT_HOST
        self.host = host.rstrip("/")
        self.timeout = DEFAULT_TIMEOUT_S if timeout is None else timeout
        # Injectable so tests can supply an httpx.MockTransport and exercise
        # request/response handling without a running Ollama.
        self._client = client or httpx.Client(timeout=self.timeout)

    def call(self, prompt: str) -> str:
        try:
            response = self._client.post(
                f"{self.host}/api/generate",
                # stream=False matters: Ollama streams newline-delimited JSON
                # by default, so without it the body is fragments rather than
                # one object.
                json={"model": self.name, "prompt": prompt, "stream": False},
            )
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Could not reach Ollama at {self.host}. Is it running? "
                f"Start it with `ollama serve`."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(
                f"Ollama at {self.host} did not respond within {self.timeout}s "
                f"for model {self.name!r}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()[:200]
            raise LLMError(
                f"Ollama returned HTTP {exc.response.status_code} for model "
                f"{self.name!r}: {detail}"
            ) from exc

        return response.json()["response"]
