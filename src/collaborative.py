"""Collaborative-filtering models: item-based k-NN and truncated SVD."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.preprocessing import normalize

from .neighbors import weighted_topk_residual


class ItemKNNRecommender:
    """Item-based CF with adjusted cosine similarity.

    Ratings are centred by each user's mean, so two movies are similar when the
    same users rated both above (or below) their personal average. Similarities
    supported by few co-raters are shrunk by ``n / (n + beta)``.
    """

    def __init__(self, k: int = 40, beta: float = 10.0, shrink: float = 1.0, chunk: int = 2000):
        self.k, self.beta, self.shrink, self.chunk = k, beta, shrink, chunk

    def fit(self, df: pd.DataFrame, n_users: int, n_items: int) -> "ItemKNNRecommender":
        user = df["user_idx"].to_numpy()
        item = df["item_idx"].to_numpy()
        r = df["rating"].to_numpy(dtype=float)
        user_mean = np.bincount(user, weights=r, minlength=n_users) / np.maximum(
            np.bincount(user, minlength=n_users), 1
        )
        Z = sparse.csr_matrix((r - user_mean[user], (item, user)), shape=(n_items, n_users))
        self.Zn = normalize(Z).astype(np.float32).tocsr()              # unit-length item vectors
        self.B = sparse.csr_matrix(
            (np.ones(len(r), dtype=np.float32), (item, user)), shape=(n_items, n_users)
        )                                                              # who rated what
        return self

    def _similarity(self, c: np.ndarray, items: np.ndarray) -> np.ndarray:
        S = (self.Zn[c] @ self.Zn[items].T).toarray()
        N = (self.B[c] @ self.B[items].T).toarray()
        return S * (N / (N + self.beta))

    def residual(self, items: np.ndarray, d: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        out = np.zeros(len(candidates))
        if len(items) == 0:
            return out
        for s in range(0, len(candidates), self.chunk):
            c = candidates[s : s + self.chunk]
            out[s : s + self.chunk] = weighted_topk_residual(
                self._similarity(c, items), d, self.k, self.shrink
            )
        return out

    def similarity_to_all(self, item: int) -> np.ndarray:
        everything = np.arange(self.Zn.shape[0])
        return self._similarity(everything, np.array([item])).ravel()

    def neighbors(self, item: int, items: np.ndarray, n: int = 3):
        if len(items) == 0:
            return items, np.zeros(0)
        s = self._similarity(np.array([item]), items).ravel()
        order = np.argsort(-s)[:n]
        return items[order], s[order]


class SVDRecommender:
    """Truncated SVD on the (user x movie) matrix of baseline residuals.

    ``V`` holds k latent "taste" dimensions for movies. A user (known or brand
    new) is projected onto those dimensions with a ridge regression on their own
    ratings ("fold-in"), and the residual for any movie is its latent vector
    dotted with the user's coordinates.
    """

    def __init__(self, k: int = 30, reg: float = 0.1):
        self.k, self.reg = k, reg

    def fit(self, df: pd.DataFrame, n_users: int, n_items: int, baseline) -> "SVDRecommender":
        resid = df["rating"].to_numpy(dtype=float) - baseline.predict_pairs(df)
        R = sparse.csr_matrix(
            (resid, (df["user_idx"].to_numpy(), df["item_idx"].to_numpy())),
            shape=(n_users, n_items),
        )
        k = min(self.k, min(R.shape) - 1)
        _, s, Vt = svds(R, k=k, random_state=0)
        order = np.argsort(-s)
        self.singular_values = s[order]
        self.V = Vt[order].T.copy()          # (n_items x k), orthonormal columns
        return self

    def user_factors(self, items: np.ndarray, d: np.ndarray) -> np.ndarray:
        Vi = self.V[items]
        A = Vi.T @ Vi + self.reg * np.eye(self.V.shape[1])
        return np.linalg.solve(A, Vi.T @ d)

    def residual(self, items: np.ndarray, d: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        if len(items) == 0:
            return np.zeros(len(candidates))
        return self.V[candidates] @ self.user_factors(items, d)
