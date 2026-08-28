"""How two vectors are compared.

Split out of `app/embeddings.py` so that comparing vectors doesn't require the
machinery for *producing* them. `app/embeddings.py` imports
`sentence_transformers` at module level, which costs ~11 seconds; anything that
only needs the arithmetic — the storage layer, and its conformance tests — was
paying that for three lines of numpy.

Keeping it here also points the dependency the right way: the storage layer
depends on how similarity is defined, not on which model produced the vectors.
"""

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine of the angle between two vectors: `dot(a, b) / (‖a‖ × ‖b‖)`.

    Cosine rather than Euclidean distance because embedding models constrain
    vector *direction* but not *magnitude* — a longer sentence can produce a
    longer vector than a near-synonymous short one, and Euclidean distance would
    read that length difference as a difference in meaning.
    """
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
