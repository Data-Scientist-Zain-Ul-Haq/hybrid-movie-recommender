"""Shared k-nearest-neighbour prediction rule used by both the content-based
and the collaborative item-KNN models."""
from __future__ import annotations

import numpy as np


def weighted_topk_residual(S: np.ndarray, d: np.ndarray, k: int, shrink: float) -> np.ndarray:
    """Similarity-weighted average of the user's residuals over the k most similar rated items.

    S      : (n_candidates, n_rated) similarity of every candidate to each rated item
    d      : (n_rated,) the user's residual (rating minus baseline) on each rated item
    shrink : added to the denominator so weakly-supported predictions fall back to 0
    """
    if S.shape[1] == 0:
        return np.zeros(S.shape[0])
    S = np.maximum(S, 0.0)
    if S.shape[1] > k:
        idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
        S = np.take_along_axis(S, idx, axis=1)
        dd = d[idx]
    else:
        dd = np.broadcast_to(d, S.shape)
    return (S * dd).sum(axis=1) / (S.sum(axis=1) + shrink)
