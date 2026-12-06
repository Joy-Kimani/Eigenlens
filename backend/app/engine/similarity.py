import numpy as np


def cosine_similarity(a: list, b: list) -> float:
    """
    Calculate cosine similarity between two vectors.
    """

    vector_a = np.array(a, dtype=float)
    vector_b = np.array(b, dtype=float)

    if vector_a.shape != vector_b.shape:
        raise ValueError("Vectors must have the same dimensions")

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Zero vectors cannot be compared")

    similarity = np.dot(vector_a, vector_b) / (norm_a * norm_b)

    return float(similarity)