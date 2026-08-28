import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from app.embeddings import EmbeddingProvider, get_default_embedder
from app.storage import CacheEntry, InMemoryBackend, StorageBackend

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD = 0.8
DEFAULT_MAX_SIZE = 1000
LATENCY_BUCKETS = ("exact", "semantic", "miss")
SNAPSHOT_VERSION = 1
DEFAULT_SNAPSHOT_PATH = Path("cache_snapshot.json")

# `CacheEntry` now lives in app/storage.py — it's the unit the storage layer
# stores, not something the matching logic owns. Re-exported here so
# `from app.cache import CacheEntry` keeps working.
__all__ = [
    "Cache",
    "CacheEntry",
    "LatencyStats",
    "LookupResult",
    "SIMILARITY_THRESHOLD",
    "DEFAULT_MAX_SIZE",
    "DEFAULT_SNAPSHOT_PATH",
    "SNAPSHOT_VERSION",
]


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
        embedder: EmbeddingProvider | None = None,
        threshold: float = SIMILARITY_THRESHOLD,
        max_size: int = DEFAULT_MAX_SIZE,
        backend: StorageBackend | None = None,
    ) -> None:
        self._store: StorageBackend = backend if backend is not None else InMemoryBackend()
        self._embedder = embedder if embedder is not None else get_default_embedder()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.threshold = threshold
        self.max_size = max_size
        self.latency = {name: LatencyStats() for name in LATENCY_BUCKETS}

    def put(self, prompt: str, response: str) -> None:
        is_new_key = prompt not in self._store
        self._store.put(
            prompt,
            CacheEntry(response=response, embedding=self._embedder.embed(prompt)),
        )

        # Eviction *policy* stays here rather than moving into the backend: the
        # backend provides the mechanism (evict_oldest), but when to invoke it —
        # only after a genuinely new key pushed the store over capacity — is a
        # cache concern, and keeping it here is what preserves the increment 3
        # semantics that a semantic hit refreshes a different key than the one
        # looked up.
        if is_new_key and len(self._store) > self.max_size:
            if self._store.evict_oldest() is not None:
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
            self._store.touch(prompt)
            self.hits += 1
            return LookupResult(
                response=exact.response, hit=True, match_type="exact", similarity=1.0
            )

        # Checked before embedding, not after: an empty store has nothing to
        # compare against, so paying for an embedding call would be pure waste.
        # This ordering is why a first-ever lookup costs microseconds.
        if not self._store:
            self.misses += 1
            return LookupResult(response=None, hit=False, match_type=None, similarity=None)

        best = self._store.search(self._embedder.embed(prompt))

        # The threshold is applied here rather than inside the backend, so the
        # best score is still available to report on a miss — that's how a
        # caller sees *how close* the nearest entry was.
        if best is not None and best.similarity >= self.threshold:
            self._store.touch(best.key)
            self.hits += 1
            return LookupResult(
                response=best.entry.response,
                hit=True,
                match_type="semantic",
                similarity=best.similarity,
            )

        self.misses += 1
        return LookupResult(
            response=None,
            hit=False,
            match_type=None,
            similarity=None if best is None else best.similarity,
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

    def save_snapshot(self, path: Path = DEFAULT_SNAPSHOT_PATH) -> int:
        """Write the store to ``path`` as JSON and return the entry count.

        Entries are written oldest-first as a *list*, not an object keyed by
        prompt: LRU recency is the store's ordering, so it has to survive the
        round trip. CPython dicts happen to preserve insertion order, but the
        JSON spec says object keys are unordered — a list makes the guarantee
        explicit instead of leaning on an implementation detail.

        Counters aren't written. They describe one process's traffic, and
        blending them across restarts (or across code versions) would produce
        exactly the kind of number that measures the workload rather than the
        cache.
        """
        path = Path(path)
        entries = [
            {
                "prompt": prompt,
                "response": entry.response,
                "embedding": entry.embedding.tolist(),
            }
            for prompt, entry in self._store.items()
        ]
        snapshot = {
            "version": SNAPSHOT_VERSION,
            "embedding_model": self._embedder.name,
            "embedding_dim": len(entries[0]["embedding"]) if entries else None,
            "entries": entries,
        }

        # Write beside the target and swap it in, so a process killed partway
        # through leaves the previous snapshot intact rather than a truncated
        # file that won't parse on the next start. os.replace is atomic on
        # both Windows and POSIX.
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(snapshot), encoding="utf-8")
        os.replace(temp, path)
        logger.info("Wrote %d cache entries to %s", len(entries), path)
        return len(entries)

    def load_snapshot(self, path: Path = DEFAULT_SNAPSHOT_PATH) -> int:
        """Restore entries from ``path``, returning how many were loaded.

        Anything wrong with the file — absent, unparseable, or written by a
        different embedding model — leaves the cache as it was and returns 0
        rather than raising. Cache contents are regenerable, so refusing to
        start would be a worse failure than starting cold. What would *not* be
        acceptable is loading a bad snapshot quietly, which is why the model
        check exists: vectors from two different models still produce
        plausible-looking similarity scores, so nothing would crash and no test
        would fail.
        """
        path = Path(path)
        if not path.exists():
            logger.info("No snapshot at %s; starting with an empty cache", path)
            return 0

        try:
            snapshot = json.loads(path.read_text(encoding="utf-8"))
            if snapshot["version"] != SNAPSHOT_VERSION:
                raise ValueError(
                    f"snapshot version {snapshot['version']!r}, "
                    f"expected {SNAPSHOT_VERSION!r}"
                )
            if snapshot["embedding_model"] != self._embedder.name:
                raise ValueError(
                    f"written by embedding model {snapshot['embedding_model']!r} "
                    f"but this cache uses {self._embedder.name!r}; vectors from "
                    f"different models are not comparable"
                )

            dim = snapshot["embedding_dim"]
            restored: list[tuple[str, CacheEntry]] = []
            for item in snapshot["entries"]:
                embedding = np.array(item["embedding"], dtype=np.float32)
                if dim is not None and embedding.size != dim:
                    raise ValueError(
                        f"entry {item['prompt']!r} has {embedding.size} dimensions, "
                        f"expected {dim}"
                    )
                restored.append(
                    (
                        item["prompt"],
                        CacheEntry(response=item["response"], embedding=embedding),
                    )
                )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ignoring snapshot at %s: %s", path, exc)
            return 0

        # A snapshot written under a larger max_size would otherwise leave the
        # cache over capacity indefinitely — put() only evicts one entry per
        # new key, so it wouldn't self-correct for a very long time. Entries are
        # oldest-first, so keeping the tail keeps the most recently used.
        if len(restored) > self.max_size:
            logger.info(
                "Dropped %d oldest entries from %s to fit max_size=%d",
                len(restored) - self.max_size,
                path,
                self.max_size,
            )
            restored = restored[-self.max_size :]

        # Handed to the backend only once fully built, so a partial failure
        # above leaves whatever was already cached untouched.
        self._store.restore(restored)
        logger.info("Loaded %d cache entries from %s", len(self._store), path)
        return len(self._store)
