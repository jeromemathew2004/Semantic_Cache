import json

import numpy as np

from app.cache import SNAPSHOT_VERSION, Cache


def _rewrite(path, **changes):
    """Load a snapshot, change fields, write it back — used to fake the
    corrupted / mismatched files that are awkward to produce for real."""
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    snapshot.update(changes)
    path.write_text(json.dumps(snapshot), encoding="utf-8")


def test_round_trip_preserves_entries(tmp_path):
    path = tmp_path / "snap.json"
    cache = Cache()
    cache.put("a", "1")
    cache.put("b", "2")
    assert cache.save_snapshot(path) == 2

    restored = Cache()
    assert restored.load_snapshot(path) == 2
    assert restored.lookup("a").response == "1"
    assert restored.lookup("b").response == "2"


def test_round_trip_preserves_embeddings_exactly(tmp_path):
    path = tmp_path / "snap.json"
    cache = Cache()
    cache.put("a", "1")
    original = cache._store["a"].embedding
    cache.save_snapshot(path)

    restored = Cache()
    restored.load_snapshot(path)
    assert np.array_equal(restored._store["a"].embedding, original)


def test_restored_embeddings_keep_float32_dtype(tmp_path):
    # tolist() produces Python floats (float64), so the dtype has to be pinned
    # on the way back in or the cache ends up mixing float32 and float64.
    path = tmp_path / "snap.json"
    cache = Cache()
    cache.put("a", "1")
    cache.save_snapshot(path)

    restored = Cache()
    restored.load_snapshot(path)
    assert restored._store["a"].embedding.dtype == np.float32


def test_round_trip_preserves_lru_order(tmp_path):
    path = tmp_path / "snap.json"
    cache = Cache(max_size=2)
    cache.put("a", "1")
    cache.put("b", "2")
    cache.lookup("a")  # "a" becomes most-recently-used, "b" the oldest
    cache.save_snapshot(path)

    restored = Cache(max_size=2)
    restored.load_snapshot(path)
    restored.put("c", "3")  # over capacity: evicts whatever is oldest

    # "b" going first proves the pre-snapshot recency ordering survived.
    assert "a" in restored._store
    assert "b" not in restored._store
    assert "c" in restored._store


def test_empty_cache_round_trips(tmp_path):
    path = tmp_path / "snap.json"
    assert Cache().save_snapshot(path) == 0

    restored = Cache()
    assert restored.load_snapshot(path) == 0
    assert restored.size == 0


def test_save_leaves_no_temp_file_behind(tmp_path):
    path = tmp_path / "snap.json"
    cache = Cache()
    cache.put("a", "1")
    cache.save_snapshot(path)
    assert list(tmp_path.iterdir()) == [path]


def test_counters_are_not_persisted(tmp_path):
    path = tmp_path / "snap.json"
    cache = Cache()
    cache.put("a", "1")
    cache.lookup("a")  # hit
    cache.lookup("zzz")  # miss
    cache.save_snapshot(path)

    restored = Cache()
    restored.load_snapshot(path)
    assert restored.size == 1  # entries came back
    assert restored.hits == 0  # traffic stats did not
    assert restored.misses == 0
    assert restored.overall_latency.count == 0


def test_missing_snapshot_is_not_an_error(tmp_path):
    cache = Cache()
    assert cache.load_snapshot(tmp_path / "does-not-exist.json") == 0
    assert cache.size == 0


def test_unparseable_snapshot_is_ignored(tmp_path):
    path = tmp_path / "snap.json"
    path.write_text("{ this is not json", encoding="utf-8")

    cache = Cache()
    assert cache.load_snapshot(path) == 0
    assert cache.size == 0


def test_snapshot_from_a_different_embedding_model_is_rejected(tmp_path):
    path = tmp_path / "snap.json"
    cache = Cache()
    cache.put("a", "1")
    cache.save_snapshot(path)
    _rewrite(path, embedding_model="some-other-model")

    restored = Cache()
    assert restored.load_snapshot(path) == 0
    assert restored.size == 0


def test_snapshot_from_an_unknown_version_is_rejected(tmp_path):
    path = tmp_path / "snap.json"
    cache = Cache()
    cache.put("a", "1")
    cache.save_snapshot(path)
    _rewrite(path, version=SNAPSHOT_VERSION + 1)

    restored = Cache()
    assert restored.load_snapshot(path) == 0


def test_snapshot_with_a_wrong_length_vector_is_rejected(tmp_path):
    path = tmp_path / "snap.json"
    cache = Cache()
    cache.put("a", "1")
    cache.save_snapshot(path)

    snapshot = json.loads(path.read_text(encoding="utf-8"))
    snapshot["entries"][0]["embedding"] = [0.1, 0.2, 0.3]
    path.write_text(json.dumps(snapshot), encoding="utf-8")

    restored = Cache()
    assert restored.load_snapshot(path) == 0


def test_failed_load_leaves_existing_entries_untouched(tmp_path):
    path = tmp_path / "snap.json"
    path.write_text("garbage", encoding="utf-8")

    cache = Cache()
    cache.put("keep", "me")
    assert cache.load_snapshot(path) == 0
    assert cache.lookup("keep").response == "me"  # not clobbered by the failure


def test_load_trims_a_snapshot_larger_than_max_size(tmp_path):
    path = tmp_path / "snap.json"
    big = Cache(max_size=10)
    for i in range(5):
        big.put(f"p{i}", str(i))
    big.save_snapshot(path)

    small = Cache(max_size=2)
    assert small.load_snapshot(path) == 2
    assert small.size == 2
    assert "p4" in small._store  # newest kept
    assert "p3" in small._store
    assert "p0" not in small._store  # oldest dropped
