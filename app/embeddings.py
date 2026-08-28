from typing import Protocol

import numpy as np
from sentence_transformers import SentenceTransformer

# Re-exported: `cosine_similarity` now lives in app/similarity.py so that
# callers needing only the arithmetic don't pay this module's
# `sentence_transformers` import. Kept importable from here so
# `from app.embeddings import cosine_similarity` still works.
from app.similarity import cosine_similarity  # noqa: F401


class EmbeddingProvider(Protocol):
    """Anything that turns text into a vector can be swapped in here. ``name``
    identifies which model produced a vector, so a persisted embedding can be
    checked against the embedder that's about to compare it — vectors from two
    different models aren't comparable, and mixing them fails silently."""

    name: str

    def embed(self, text: str) -> np.ndarray: ...


DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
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
