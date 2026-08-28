"""Where cache entries live, and how they're searched.

`Cache` depends on the `StorageBackend` protocol below rather than on a concrete
container, so the same matching logic can run over an `OrderedDict` in this
process or a Postgres table with a pgvector index. `InMemoryBackend` is the
reference implementation: it is what the cache used inline before this layer
existed, moved behind the interface unchanged.

**Why `search()` is part of storage rather than a separate index.** A backend
that could only be iterated would force every similarity comparison to happen in
Python, which is exactly what a pgvector or Redis-vector backend exists to
avoid — those push the nearest-neighbour query into the store itself, against a
real index. Making `search` part of the contract from the start is what keeps
adding such a backend an additive change rather than a breaking one.
"""

from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.embeddings import cosine_similarity


@dataclass
class CacheEntry:
    """One stored prompt's payload: the response, and the vector that was
    computed from the prompt at write time (not recomputed per lookup)."""

    response: str
    embedding: np.ndarray


@dataclass
class SearchHit:
    """The nearest stored entry to a query vector, and how near it was.

    Returned regardless of any threshold — the caller decides what counts as a
    match. That is deliberate: `Cache` reports the best similarity even on a
    miss, so a backend that filtered by threshold internally would throw away
    the number needed to say *how close* the nearest entry was.
    """

    key: str
    entry: CacheEntry
    similarity: float


class StorageBackend(Protocol):
    """The storage contract `Cache` actually depends on.

    Deliberately synchronous. Both `psycopg` and `redis-py` ship capable sync
    clients, and FastAPI already runs sync route handlers in a threadpool, so a
    blocking backend call doesn't stall the event loop. An async protocol would
    buy more concurrency per process at the cost of changing every caller and
    every test — a separable decision, not a prerequisite.

    The mapping dunders are part of the contract, not incidental: a keyed store
    genuinely is a mapping, and callers (including the test suite) read it that
    way.
    """

    def get(self, key: str) -> CacheEntry | None: ...

    def put(self, key: str, entry: CacheEntry) -> None: ...

    def touch(self, key: str) -> None:
        """Mark `key` as most recently used. Separate from `get` because a
        semantic hit refreshes the recency of the *matched* entry, which is not
        the key that was looked up."""
        ...

    def evict_oldest(self) -> str | None:
        """Remove and return the least recently used key, or None if empty."""
        ...

    def search(self, vector: np.ndarray) -> SearchHit | None:
        """Nearest stored entry to `vector`, or None if the store is empty."""
        ...

    def items(self) -> Iterator[tuple[str, CacheEntry]]:
        """Every entry, least recently used first."""
        ...

    def restore(self, entries: Iterable[tuple[str, CacheEntry]]) -> None:
        """Replace all contents, preserving the given order as recency order."""
        ...

    def clear(self) -> None: ...

    def __len__(self) -> int: ...

    def __contains__(self, key: str) -> bool: ...

    def __getitem__(self, key: str) -> CacheEntry: ...


class InMemoryBackend:
    """Process-local storage backed by an `OrderedDict`.

    The `OrderedDict` does double duty as the LRU recency tracker: it preserves
    insertion order and lets that order be rearranged in O(1), which is exactly
    the pair of primitives LRU needs. `search` is a brute-force cosine scan,
    which is the right choice below roughly 50k entries — the scan is a fraction
    of the embedding call the lookup already has to make.
    """

    def __init__(self) -> None:
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()

    def get(self, key: str) -> CacheEntry | None:
        return self._entries.get(key)

    def put(self, key: str, entry: CacheEntry) -> None:
        self._entries[key] = entry
        self._entries.move_to_end(key)

    def touch(self, key: str) -> None:
        self._entries.move_to_end(key)

    def evict_oldest(self) -> str | None:
        if not self._entries:
            return None
        key, _ = self._entries.popitem(last=False)
        return key

    def search(self, vector: np.ndarray) -> SearchHit | None:
        best: SearchHit | None = None
        for key, entry in self._entries.items():
            similarity = cosine_similarity(vector, entry.embedding)
            if best is None or similarity > best.similarity:
                best = SearchHit(key=key, entry=entry, similarity=similarity)
        return best

    def items(self) -> Iterator[tuple[str, CacheEntry]]:
        return iter(self._entries.items())

    def restore(self, entries: Iterable[tuple[str, CacheEntry]]) -> None:
        self._entries = OrderedDict(entries)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def __getitem__(self, key: str) -> CacheEntry:
        return self._entries[key]
