import json

import httpx
import pytest

from app.llm import DEFAULT_HOST, DEFAULT_MODEL, LLMError, OllamaProvider

# These tests never touch the network. httpx.MockTransport lets the real
# request/response handling run against a stub, so provider behaviour is
# testable on a machine with no Ollama installed.


def _stub(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def clear_env(monkeypatch):
    monkeypatch.delenv("SEMCACHE_LLM_MODEL", raising=False)
    monkeypatch.delenv("SEMCACHE_LLM_HOST", raising=False)


def test_defaults_to_the_small_fast_model():
    provider = OllamaProvider()
    assert provider.name == DEFAULT_MODEL == "llama3.2:1b"
    assert provider.host == DEFAULT_HOST


def test_env_var_overrides_the_default(monkeypatch):
    monkeypatch.setenv("SEMCACHE_LLM_MODEL", "llama3.2:3b")
    assert OllamaProvider().name == "llama3.2:3b"


def test_constructor_argument_beats_the_env_var(monkeypatch):
    monkeypatch.setenv("SEMCACHE_LLM_MODEL", "llama3.2:3b")
    assert OllamaProvider(model="mistral").name == "mistral"


def test_host_follows_the_same_precedence(monkeypatch):
    monkeypatch.setenv("SEMCACHE_LLM_HOST", "http://envhost:1234")
    assert OllamaProvider().host == "http://envhost:1234"
    assert OllamaProvider(host="http://arghost:9999").host == "http://arghost:9999"


def test_trailing_slash_on_host_is_stripped():
    # Otherwise the request URL would contain a double slash.
    assert OllamaProvider(host="http://localhost:11434/").host == "http://localhost:11434"


def test_call_posts_the_expected_body_and_returns_the_response_field():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"response": "Because of Rayleigh scattering."})

    provider = OllamaProvider(client=_stub(handler))
    assert provider.call("Why is the sky blue?") == "Because of Rayleigh scattering."
    assert seen["model"] == "llama3.2:1b"
    assert seen["prompt"] == "Why is the sky blue?"
    # Without this Ollama streams newline-delimited JSON and the body is
    # fragments rather than one object.
    assert seen["stream"] is False
    assert seen["url"] == "http://localhost:11434/api/generate"


def test_connection_failure_says_ollama_may_not_be_running():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(LLMError, match="Is it running"):
        OllamaProvider(client=_stub(handler)).call("hello")


def test_http_error_surfaces_the_status_and_model():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text='{"error":"model not found"}')

    with pytest.raises(LLMError, match="404") as exc:
        OllamaProvider(model="nonexistent", client=_stub(handler)).call("hello")
    assert "nonexistent" in str(exc.value)


def test_timeout_is_reported_as_an_llm_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    with pytest.raises(LLMError, match="did not respond"):
        OllamaProvider(client=_stub(handler)).call("hello")
