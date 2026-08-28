from typing import Protocol

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingProvider(Protocol):
    """Anything that turns text into a vector can be swapped in here. ``name``
    identifies which model produced a vector, so a persisted embedding can be
    checked against the embedder that's about to compare it — vectors from two
    different models aren't comparable, and mixing them fails silently."""

    name: str

    def embed(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model = SentenceTransformer(model_name)
        self.name = model_name

    def embed(self, text: str) -> np.ndarray:
        return self._model.encode(text)


_default_embedder: EmbeddingProvider | None = None


def get_default_embedder() -> EmbeddingProvider:
    global _default_embedder
    if _default_embedder is None:
        _default_embedder = SentenceTransformerEmbedder()
    return _default_embedder


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
