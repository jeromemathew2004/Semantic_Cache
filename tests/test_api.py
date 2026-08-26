import pytest
from fastapi.testclient import TestClient

from app.main import app, cache

CAPITAL_PROMPT = "What is the capital of France?"
CAPITAL_PARAPHRASE = "What's the capital city of France?"
UNRELATED_PROMPT = "How do I bake a chocolate cake?"


@pytest.fixture(autouse=True)
def reset_cache():
    cache._store.clear()
    cache.hits = 0
    cache.misses = 0


client = TestClient(app)


def test_put_then_lookup_exact_match_hits():
    client.put("/cache", json={"prompt": "hello", "response": "world"})
    response = client.post("/cache/lookup", json={"prompt": "hello"})
    assert response.json() == {
        "hit": True,
        "response": "world",
        "match_type": "exact",
        "similarity": 1.0,
    }


def test_lookup_unseen_prompt_on_empty_cache_misses():
    response = client.post("/cache/lookup", json={"prompt": "nope"})
    assert response.json() == {
        "hit": False,
        "response": None,
        "match_type": None,
        "similarity": None,
    }


def test_lookup_semantic_paraphrase_hits():
    client.put("/cache", json={"prompt": CAPITAL_PROMPT, "response": "Paris"})
    response = client.post("/cache/lookup", json={"prompt": CAPITAL_PARAPHRASE}).json()
    assert response["hit"] is True
    assert response["response"] == "Paris"
    assert response["match_type"] == "semantic"
    assert response["similarity"] >= cache.threshold


def test_lookup_unrelated_prompt_misses_but_reports_best_similarity():
    client.put("/cache", json={"prompt": CAPITAL_PROMPT, "response": "Paris"})
    response = client.post("/cache/lookup", json={"prompt": UNRELATED_PROMPT}).json()
    assert response["hit"] is False
    assert response["response"] is None
    assert response["match_type"] is None
    assert response["similarity"] is not None
    assert response["similarity"] < cache.threshold


def test_stats_reflect_put_and_lookup_activity():
    client.put("/cache", json={"prompt": "hello", "response": "world"})
    client.post("/cache/lookup", json={"prompt": "hello"})  # hit
    client.post("/cache/lookup", json={"prompt": "hello"})  # hit
    client.post("/cache/lookup", json={"prompt": UNRELATED_PROMPT})  # miss

    response = client.get("/stats")
    assert response.json() == {
        "size": 1,
        "hits": 2,
        "misses": 1,
        "hit_rate": 2 / 3,
    }
