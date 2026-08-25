class Cache:
    """Exact-match in-memory prompt cache."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}
        self.hits = 0
        self.misses = 0

    def put(self, prompt: str, response: str) -> None:
        self._store[prompt] = response

    def get(self, prompt: str) -> str | None:
        if prompt in self._store:
            self.hits += 1
            return self._store[prompt]
        self.misses += 1
        return None

    @property
    def size(self) -> int:
        return len(self._store)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total
