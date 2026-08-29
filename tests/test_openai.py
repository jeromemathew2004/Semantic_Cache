"""Tests for OpenAIProvider.

These never touch the network. `httpx.MockTransport` lets the real
request-building and response-handling code run against a stub, so
this suite passes on a machine with no API key — which is every
machine this project has run on.

What that means honestly: these catch a malformed request body, a
missing header, a mishandled 401, a response shape change. They
cannot catch a wrong assumption about what the live API returns.
See `docs/build-log.md`.
"""

import httpx
import pytest

from app.llm import LLMError
from app.openai import DEFAULT_BASE_URL, DEFAULT_MODEL, OpenAIProvider


def _stub(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _ok(text: str = "Paris", finish_reason: str = "stop"):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": finish_reason,
                    }
                ]
            },
        )

    return handler


@pytest.fixture(autouse=True)
def clear_openai_env(monkeypatch):
    for name in ("OPENAI_API_KEY", "SEMCACHE_OPENAI_MODEL", "SEMCACHE_OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


# --- configuration ------------------------------------------------


def test_defaults():
    provider = OpenAIProvider(api_key="k")
    assert provider.name == DEFAULT_MODEL
    assert provider.base_url == DEFAULT_BASE_URL


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("SEMCACHE_OPENAI_MODEL", "gpt-4o")
    monkeypatch.setenv("SEMCACHE_OPENAI_BASE_URL", "https://proxy.internal/v1")
    provider = OpenAIProvider(api_key="k")
    assert provider.name == "gpt-4o"
    assert provider.base_url == "https://proxy.internal/v1"


def test_constructor_beats_env_var(monkeypatch):
    # The ordering that lets one script run against several models.
    monkeypatch.setenv("SEMCACHE_OPENAI_MODEL", "gpt-4o")
    assert OpenAIProvider(model="gpt-4o-mini", api_key="k").name == "gpt-4o-mini"


def test_trailing_slash_on_base_url_is_stripped():
    # Otherwise the request URL contains a double slash.
    provider = OpenAIProvider(api_key="k", base_url="https://api.openai.com/v1/")
    assert provider.base_url == "https://api.openai.com/v1"


# --- the request ---------------------------------------------------


def test_call_sends_the_expected_request():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = httpx.Response(200, content=request.content).json()
        return _ok()(request)

    provider = OpenAIProvider(api_key="sk-test", client=_stub(handler))
    assert provider.call("What is the capital of France?") == "Paris"

    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == DEFAULT_MODEL
    assert seen["body"]["messages"] == [
        {"role": "user", "content": "What is the capital of France?"}
    ]


def test_api_key_is_read_at_call_time_not_construction(monkeypatch):
    # So a key exported after the provider is built still works, and so
    # constructing a provider without one is not itself an error.
    provider = OpenAIProvider(client=_stub(_ok()))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-late")
    assert provider.call("hi") == "Paris"


def test_missing_api_key_is_an_actionable_error():
    provider = OpenAIProvider(client=_stub(_ok()))
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        provider.call("hi")


# --- errors --------------------------------------------------------


def test_401_says_the_key_was_rejected():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401, json={"error": {"message": "Incorrect API key provided: sk-xxx"}}
        )

    with pytest.raises(LLMError, match="rejected the API key") as exc:
        OpenAIProvider(api_key="bad", client=_stub(handler)).call("hi")
    # The provider's message is what tells the reader which of the two
    # 401 causes they hit, so it has to survive.
    assert "Incorrect API key" in str(exc.value)


def test_429_surfaces_the_reason_because_quota_and_rate_limit_differ():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": "You exceeded your current quota"}},
        )

    with pytest.raises(LLMError, match="exceeded your current quota"):
        OpenAIProvider(api_key="k", client=_stub(handler)).call("hi")


def test_connection_error_is_an_llm_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(LLMError, match="Could not reach OpenAI"):
        OpenAIProvider(api_key="k", client=_stub(handler)).call("hi")


def test_timeout_is_an_llm_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMError, match="did not respond within"):
        OpenAIProvider(api_key="k", client=_stub(handler)).call("hi")


def test_error_body_that_is_not_json_still_produces_a_message():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="<html>Bad Gateway</html>")

    with pytest.raises(LLMError, match="500"):
        OpenAIProvider(api_key="k", client=_stub(handler)).call("hi")


# --- response shape ------------------------------------------------


def test_unexpected_response_shape_raises_rather_than_caching_none():
    # The whole point of the cache is that an answer is stored and served
    # again, so a shape change must not silently cache a null.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    with pytest.raises(LLMError, match="Unexpected response shape"):
        OpenAIProvider(api_key="k", client=_stub(handler)).call("hi")


def test_null_content_raises_rather_than_caching_an_empty_string():
    # A refusal or a tool call arrives with content null. Caching "" under
    # the prompt would poison the cache for every later paraphrase of it.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": None}, "finish_reason": "refusal"}]},
        )

    with pytest.raises(LLMError, match="no text content"):
        OpenAIProvider(api_key="k", client=_stub(handler)).call("hi")
