"""Content-based model: movies are similar if their genres / tags / decade are similar."""
from __future__ import annotations

import numpy as np

from .neighbors import weighted_topk_residual


class ContentBasedRecommender:
    """k-NN in TF-IDF space.

    A candidate movie's residual is the similarity-weighted average of the
    residuals the user gave to the k most *content-similar* movies they rated.
    """

    def __init__(self, X, k: int = 30, shrink: float = 1.0, chunk: int = 3000):
        self.X = X  # L2-normalised sparse (n_items x n_features)
        self.k, self.shrink, self.chunk = k, shrink, chunk

    def residual(self, items: np.ndarray, d: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        out = np.zeros(len(candidates))
        if len(items) == 0:
            return out
        Xi = self.X[items].T.tocsc()
        for s in range(0, len(candidates), self.chunk):
            c = candidates[s : s + self.chunk]
            S = (self.X[c] @ Xi).toarray()          # cosine similarity
            out[s : s + self.chunk] = weighted_topk_residual(S, d, self.k, self.shrink)
        return out

    def similarity_to_all(self, item: int) -> np.ndarray:
        """Cosine similarity of one movie to every movie."""
        return (self.X @ self.X[item].T).toarray().ravel()

    def neighbors(self, item: int, items: np.ndarray, n: int = 3):
        """Which of ``items`` is most content-similar to ``item`` (for explanations)."""
        if len(items) == 0:
            return items, np.zeros(0)
        s = (self.X[item] @ self.X[items].T).toarray().ravel()
        order = np.argsort(-s)[:n]
        return items[order], s[order]
