"""Cosine retrieval implemented with NumPy only.

This module performs nearest-neighbor search by cosine similarity, which is a
good fit for embedding-based artwork retrieval because semantically similar
items have nearby normalized vectors. Since the vectors are L2-normalized,
cosine similarity reduces to a fast dot product.
"""

from __future__ import annotations

import numpy as np


def cosine_search(query_vec: np.ndarray, corpus_vecs: np.ndarray, top_k: int = 50) -> list[int]:
    """Return the indices of the top_k most similar corpus vectors."""
    if query_vec.ndim != 1:
        raise ValueError("query_vec must have shape (D,)")
    if corpus_vecs.ndim != 2:
        raise ValueError("corpus_vecs must have shape (N, D)")
    if corpus_vecs.shape[1] != query_vec.shape[0]:
        raise ValueError("query_vec and corpus_vecs must share the same embedding dimension")
    if top_k <= 0:
        return []

    similarities = corpus_vecs @ query_vec
    k = min(top_k, similarities.shape[0])
    top_indices = np.argpartition(-similarities, kth=k - 1)[:k]
    sorted_indices = top_indices[np.argsort(-similarities[top_indices])]
    return sorted_indices.tolist()
