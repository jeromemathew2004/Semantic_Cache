"""Conformance tests for the StorageBackend contract.

Written against the *protocol*, not against `InMemoryBackend` specifically:
every test goes through the `backend` fixture, so a second implementation
(increment 11's Postgres backend) can be added to `BACKENDS` and validated
against exactly these expectations without the tests changing.

Vectors here are hand-made orthonormal ones rather than real embeddings. The
storage contract is about ordering and retrieval, so loading a 90 MB model would
make the suite slow without adding signal — and orthonormal vectors give exact
expected similarities (1.0 and 0.0) instead of approximate ones.
"""

import os

import numpy as np
import pytest

from app.storage import CacheEntry, InMemoryBackend

POSTGRES_DSN = os.getenv("SEMCACHE_TEST_POSTGRES_DSN")


def _in_memory():
    return InMemoryBackend()


def _postgres():
    """Skips when no database is configured, so the suite stays green on a
    machine without Postgres — but **fails** under CI.

    A silent skip reads exactly like a pass. Locally that is the right trade:
    someone reading the project shouldn't need a database to run the tests. In
    CI it is a trap, because a service container that failed to start would
    leave the suite green with a quarter of the storage coverage missing and
    nothing in the output saying so. GitHub Actions sets `CI` automatically, so
    this needs no extra configuration.
    """
    if not POSTGRES_DSN:
        if os.getenv("CI"):
            pytest.fail(
                "SEMCACHE_TEST_POSTGRES_DSN is not set under CI. The Postgres "
                "conformance tests must run there - check the service container."
            )
        pytest.skip("SEMCACHE_TEST_POSTGRES_DSN not set")
    from app.postgres import PostgresBackend

    backend = PostgresBackend(dsn=POSTGRES_DSN, dimension=3, table="conformance_test")
    backend.clear()  # each test starts from a known-empty table
    return backend


BACKENDS = [_in_memory, _postgres]


@pytest.fixture(params=BACKENDS, ids=lambda factory: factory.__name__.strip("_"))
def backend(request):
    return request.param()


X = (1.0, 0.0, 0.0)
Y = (0.0, 1.0, 0.0)
Z = (0.0, 0.0, 1.0)


def vec(values) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def entry(response: str, values=X) -> CacheEntry:
    return CacheEntry(response=response, embedding=vec(values))


def keys(backend) -> list[str]:
    return [key for key, _ in backend.items()]


# --- get / put ------------------------------------------------------------


def test_get_returns_none_for_an_unknown_key(backend):
    assert backend.get("nope") is None


def test_put_then_get_round_trips(backend):
    backend.put("a", entry("one"))
    stored = backend.get("a")
    assert stored is not None
    assert stored.response == "one"
    assert np.array_equal(stored.embedding, vec(X))


def test_put_on_an_existing_key_overwrites_rather_than_duplicating(backend):
    backend.put("a", entry("first"))
    backend.put("a", entry("second"))
    assert backend.get("a").response == "second"
    assert len(backend) == 1


def test_put_marks_the_key_most_recently_used(backend):
    backend.put("a", entry("1"))
    backend.put("b", entry("2"))
    backend.put("a", entry("updated"))  # re-put should refresh recency
    assert keys(backend) == ["b", "a"]


# --- recency and eviction -------------------------------------------------


def test_touch_moves_a_key_to_most_recently_used(backend):
    backend.put("a", entry("1"))
    backend.put("b", entry("2"))
    backend.touch("a")
    assert keys(backend) == ["b", "a"]


def test_touch_on_an_unknown_key_raises(backend):
    # Pinned deliberately: `Cache` only ever touches keys it has just found, so
    # this case shouldn't arise. Defining it as an error rather than a silent
    # no-op means a caller that loses track of that invariant finds out.
    with pytest.raises(KeyError):
        backend.touch("never-stored")


def test_evict_oldest_removes_and_returns_the_least_recently_used(backend):
    backend.put("a", entry("1"))
    backend.put("b", entry("2"))
    backend.put("c", entry("3"))
    assert backend.evict_oldest() == "a"
    assert "a" not in backend
    assert keys(backend) == ["b", "c"]


def test_evict_oldest_respects_touch_order(backend):
    backend.put("a", entry("1"))
    backend.put("b", entry("2"))
    backend.touch("a")  # "b" is now the oldest
    assert backend.evict_oldest() == "b"


def test_evict_oldest_on_an_empty_store_returns_none(backend):
    assert backend.evict_oldest() is None


# --- search ---------------------------------------------------------------


def test_search_on_an_empty_store_returns_none(backend):
    assert backend.search(vec(X)) is None


def test_search_finds_the_nearest_entry(backend):
    backend.put("x", entry("about x", X))
    backend.put("y", entry("about y", Y))

    hit = backend.search(vec(Y))
    assert hit.key == "y"
    assert hit.entry.response == "about y"
    assert hit.similarity == pytest.approx(1.0)


def test_search_returns_the_nearest_entry_even_when_it_is_dissimilar(backend):
    # The backend does not apply a threshold — `Cache` does. This is what lets
    # a miss still report how close the nearest entry was.
    backend.put("x", entry("about x", X))

    hit = backend.search(vec(Y))
    assert hit is not None
    assert hit.key == "x"
    assert hit.similarity == pytest.approx(0.0)


def test_search_picks_the_better_of_two_candidates(backend):
    backend.put("x", entry("about x", X))
    backend.put("z", entry("about z", Z))

    hit = backend.search(vec((0.9, 0.0, 0.1)))
    assert hit.key == "x"


def test_search_breaks_ties_in_favour_of_the_older_entry(backend):
    # Two identical vectors: the comparison is strict, so the first one
    # encountered wins, and iteration is oldest-first. Pinned because it is
    # currently a consequence of the implementation rather than a stated rule,
    # and a backend ordering by `ORDER BY ... LIMIT 1` could easily differ.
    backend.put("older", entry("first", X))
    backend.put("newer", entry("second", X))

    hit = backend.search(vec(X))
    assert hit.key == "older"


# --- iteration, restore, clear -------------------------------------------


def test_items_yields_least_recently_used_first(backend):
    backend.put("a", entry("1"))
    backend.put("b", entry("2"))
    backend.put("c", entry("3"))
    backend.touch("a")
    assert keys(backend) == ["b", "c", "a"]


def test_items_on_an_empty_store_yields_nothing(backend):
    assert list(backend.items()) == []


def test_restore_replaces_all_existing_contents(backend):
    backend.put("old", entry("gone"))
    backend.restore([("new", entry("kept"))])
    assert "old" not in backend
    assert backend.get("new").response == "kept"
    assert len(backend) == 1


def test_restore_treats_the_given_order_as_recency_order(backend):
    backend.restore(
        [("a", entry("1")), ("b", entry("2")), ("c", entry("3"))]
    )
    assert keys(backend) == ["a", "b", "c"]
    assert backend.evict_oldest() == "a"


def test_restore_with_no_entries_empties_the_store(backend):
    backend.put("a", entry("1"))
    backend.restore([])
    assert len(backend) == 0


def test_clear_removes_everything(backend):
    backend.put("a", entry("1"))
    backend.put("b", entry("2"))
    backend.clear()
    assert len(backend) == 0
    assert backend.get("a") is None


# --- mapping protocol -----------------------------------------------------


def test_len_counts_distinct_keys(backend):
    assert len(backend) == 0
    backend.put("a", entry("1"))
    backend.put("b", entry("2"))
    backend.put("a", entry("overwrite"))
    assert len(backend) == 2


def test_contains_reflects_membership(backend):
    backend.put("a", entry("1"))
    assert "a" in backend
    assert "b" not in backend


def test_getitem_returns_the_entry(backend):
    backend.put("a", entry("1"))
    assert backend["a"].response == "1"


def test_getitem_raises_for_an_unknown_key(backend):
    with pytest.raises(KeyError):
        backend["nope"]


def test_an_empty_backend_is_falsey(backend):
    # `Cache._lookup` relies on this: `if not self._store` is what skips the
    # embedding call entirely on a lookup against an empty cache.
    assert not backend
    backend.put("a", entry("1"))
    assert backend
