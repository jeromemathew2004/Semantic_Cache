import pytest
from fastapi.testclient import TestClient

from app.main import app, cache


@pytest.fixture(autouse=True)
def reset_cache():
    cache._store.clear()
    cache.hits = 0
    cache.misses = 0


client = TestClient(app)


def test_put_then_lookup_hits():
    client.put("/cache", json={"prompt": "hello", "response": "world"})
    response = client.post("/cache/lookup", json={"prompt": "hello"})
    assert response.json() == {"hit": True, "response": "world"}


def test_lookup_unseen_prompt_misses():
    response = client.post("/cache/lookup", json={"prompt": "nope"})
    assert response.json() == {"hit": False, "response": None}


def test_stats_reflect_put_and_lookup_activity():
    client.put("/cache", json={"prompt": "hello", "response": "world"})
    client.post("/cache/lookup", json={"prompt": "hello"})  # hit
    client.post("/cache/lookup", json={"prompt": "hello"})  # hit
    client.post("/cache/lookup", json={"prompt": "missing"})  # miss

    response = client.get("/stats")
    assert response.json() == {
        "size": 1,
        "hits": 2,
        "misses": 1,
        "hit_rate": 2 / 3,
    }
