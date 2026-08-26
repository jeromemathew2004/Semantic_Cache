from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.embeddings import Embedder, cosine_similarity, get_default_embedder

SIMILARITY_THRESHOLD = 0.8


@dataclass
class CacheEntry:
    response: str
    embedding: np.ndarray


@dataclass
class LookupResult:
    response: str | None
    hit: bool
    match_type: Literal["exact", "semantic"] | None
    similarity: float | None


class Cache:
    """Exact-match + brute-force semantic-match in-memory prompt cache."""

    def __init__(
        self, embedder: Embedder | None = None, threshold: float = SIMILARITY_THRESHOLD
    ) -> None:
        self._store: dict[str, CacheEntry] = {}
        self._embedder = embedder if embedder is not None else get_default_embedder()
        self.hits = 0
        self.misses = 0
        self.threshold = threshold

    def put(self, prompt: str, response: str) -> None:
        self._store[prompt] = CacheEntry(
            response=response, embedding=self._embedder.embed(prompt)
        )

    def lookup(self, prompt: str) -> LookupResult:
        exact = self._store.get(prompt)
        if exact is not None:
            self.hits += 1
            return LookupResult(
                response=exact.response, hit=True, match_type="exact", similarity=1.0
            )

        if not self._store:
            self.misses += 1
            return LookupResult(response=None, hit=False, match_type=None, similarity=None)

        query_embedding = self._embedder.embed(prompt)
        best_entry = None
        best_similarity = -1.0
        for entry in self._store.values():
            similarity = cosine_similarity(query_embedding, entry.embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_entry = entry

        if best_similarity >= self.threshold:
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
