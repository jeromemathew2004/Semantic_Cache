import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.embeddings import Embedder, cosine_similarity, get_default_embedder

SIMILARITY_THRESHOLD = 0.8
DEFAULT_MAX_SIZE = 1000
LATENCY_BUCKETS = ("exact", "semantic", "miss")


@dataclass
class CacheEntry:
    response: str
    embedding: np.ndarray


@dataclass
class LatencyStats:
    """Running total of lookup time for one outcome bucket. Only a count and a
    sum are kept, so the memory cost doesn't grow with the number of lookups —
    which also means only the mean is recoverable, not percentiles."""

    count: int = 0
    total_ms: float = 0.0

    def record(self, elapsed_ms: float) -> None:
        self.count += 1
        self.total_ms += elapsed_ms

    @property
    def mean_ms(self) -> float | None:
        if self.count == 0:
            return None
        return self.total_ms / self.count


@dataclass
class LookupResult:
    response: str | None
    hit: bool
    match_type: Literal["exact", "semantic"] | None
    similarity: float | None


class Cache:
    """Exact-match + brute-force semantic-match in-memory prompt cache, with
    least-recently-used eviction once it grows past ``max_size`` entries."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        threshold: float = SIMILARITY_THRESHOLD,
        max_size: int = DEFAULT_MAX_SIZE,
    ) -> None:
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self._embedder = embedder if embedder is not None else get_default_embedder()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.threshold = threshold
        self.max_size = max_size
        self.latency = {name: LatencyStats() for name in LATENCY_BUCKETS}

    def put(self, prompt: str, response: str) -> None:
        is_new_key = prompt not in self._store
        self._store[prompt] = CacheEntry(
            response=response, embedding=self._embedder.embed(prompt)
        )
        self._store.move_to_end(prompt)

        if is_new_key and len(self._store) > self.max_size:
            self._store.popitem(last=False)
            self.evictions += 1

    def lookup(self, prompt: str) -> LookupResult:
        """Time the lookup and file the result under the bucket it landed in.
        The timing lives out here, wrapped around ``_lookup``, so there's one
        place recording it rather than a line at each of ``_lookup``'s four
        exits."""
        start = time.perf_counter()
        result = self._lookup(prompt)
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.latency[result.match_type or "miss"].record(elapsed_ms)
        return result

    def _lookup(self, prompt: str) -> LookupResult:
        exact = self._store.get(prompt)
        if exact is not None:
            self._store.move_to_end(prompt)
            self.hits += 1
            return LookupResult(
                response=exact.response, hit=True, match_type="exact", similarity=1.0
            )

        if not self._store:
            self.misses += 1
            return LookupResult(response=None, hit=False, match_type=None, similarity=None)

        query_embedding = self._embedder.embed(prompt)
        best_key = None
        best_entry = None
        best_similarity = -1.0
        for key, entry in self._store.items():
            similarity = cosine_similarity(query_embedding, entry.embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_key = key
                best_entry = entry

        if best_similarity >= self.threshold:
            self._store.move_to_end(best_key)
            self.hits += 1
            return LookupResult(
                response=best_entry.response,
                hit=True,
                match_type="semantic",
                similarity=best_similarity,
            )

        self.misses += 1
        return LookupResult(
            response=None, hit=False, match_type=None, similarity=best_similarity
        )

    @property
    def size(self) -> int:
        return len(self._store)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total

    @property
    def overall_latency(self) -> LatencyStats:
        """Every bucket combined. Derived rather than tracked separately so it
        can't drift out of sync with the per-bucket numbers."""
        return LatencyStats(
            count=sum(stats.count for stats in self.latency.values()),
            total_ms=sum(stats.total_ms for stats in self.latency.values()),
        )
