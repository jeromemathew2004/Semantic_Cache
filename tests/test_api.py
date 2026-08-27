import pytest
from fastapi.testclient import TestClient

from app import main
from app.main import app, cache

CAPITAL_PROMPT = "What is the capital of France?"
CAPITAL_PARAPHRASE = "What's the capital city of France?"
UNRELATED_PROMPT = "How do I bake a chocolate cake?"


@pytest.fixture(autouse=True)
def reset_cache():
    cache._store.clear()
    cache.hits = 0
    cache.misses = 0
    cache.evictions = 0
    for stats in cache.latency.values():
        stats.count = 0
        stats.total_ms = 0.0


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

    body = client.get("/stats").json()
    assert body["size"] == 1
    assert body["max_size"] == cache.max_size
    assert body["hits"] == 2
    assert body["misses"] == 1
    assert body["hit_rate"] == 2 / 3
    assert body["evictions"] == 0


def test_stats_report_latency_per_outcome_bucket():
    client.put("/cache", json={"prompt": CAPITAL_PROMPT, "response": "Paris"})
    client.post("/cache/lookup", json={"prompt": CAPITAL_PROMPT})  # exact
    client.post("/cache/lookup", json={"prompt": CAPITAL_PARAPHRASE})  # semantic
    client.post("/cache/lookup", json={"prompt": UNRELATED_PROMPT})  # miss

    latency = client.get("/stats").json()["latency"]
    assert latency["exact"]["count"] == 1
    assert latency["semantic"]["count"] == 1
    assert latency["miss"]["count"] == 1
    assert latency["overall"]["count"] == 3
    assert latency["exact"]["mean_ms"] > 0


def test_stats_report_null_mean_for_an_unused_latency_bucket():
    latency = client.get("/stats").json()["latency"]
    assert latency["exact"]["count"] == 0
    assert latency["exact"]["mean_ms"] is None


def test_lifespan_saves_on_shutdown_and_reloads_on_startup(tmp_path, monkeypatch):
    # The module-level `client` above is never used as a context manager, so
    # lifespan doesn't run for the other tests — no stray snapshot files. This
    # test opts in explicitly, pointed at tmp_path.
    monkeypatch.setattr(main, "SNAPSHOT_PATH", tmp_path / "snap.json")

    with TestClient(app) as started:
        started.put("/cache", json={"prompt": "persisted", "response": "yes"})
    assert (tmp_path / "snap.json").exists()

    cache._store.clear()  # simulate the process going away

    with TestClient(app) as restarted:
        body = restarted.post("/cache/lookup", json={"prompt": "persisted"}).json()
    assert body["hit"] is True
    assert body["response"] == "yes"
