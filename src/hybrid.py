"""Weighted hybrid recommender.

    prediction = baseline
               + w_cb  * content residual
               + w_knn * c_i * item-KNN residual
               + w_svd * c_i * SVD residual           c_i = n_i / (n_i + conf)

``c_i`` is a per-movie confidence: a movie nobody has rated yet (n_i = 0) has
c_i = 0, so the collaborative weight is handed over to the content model. That
is how the hybrid copes with the item cold-start problem.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MODES = ("baseline", "cb", "knn", "svd", "hybrid")


def contributions(comp: dict, weights, conf: float, pop_weight: float = 1.0) -> dict:
    """Split a hybrid prediction into its additive parts.

    ``pop_weight`` (gamma) scales the movie bias inside the baseline. gamma = 1 is the plain
    predicted rating; gamma < 1 damps popularity so that personalised signal counts more
    when *ordering* a top-N list.
    """
    w_cb, w_knn, w_svd = weights
    c = comp["n_item"] / (comp["n_item"] + conf) if conf > 0 else np.ones_like(comp["n_item"])
    return {
        "base": comp["base"] - (1.0 - pop_weight) * comp["b_i"],
        "cb": (w_cb + (w_knn + w_svd) * (1 - c)) * comp["cb"],
        "knn": w_knn * c * comp["knn"],
        "svd": w_svd * c * comp["svd"],
    }


def combine(comp: dict, mode: str, weights, conf: float, clip: bool = True, pop_weight: float = 1.0) -> np.ndarray:
    """Predicted rating (or ranking score if clip=False) for one model or the hybrid."""
    base = comp["base"] - (1.0 - pop_weight) * comp["b_i"]
    if mode == "baseline":
        raw = base
    elif mode in ("cb", "knn", "svd"):
        raw = base + comp[mode]
    elif mode == "hybrid":
        raw = sum(contributions(comp, weights, conf, pop_weight).values())
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return np.clip(raw, 0.5, 5.0) if clip else raw


class HybridRecommender:
    def __init__(self, baseline, content=None, knn=None, svd=None, weights=(1 / 3, 1 / 3, 1 / 3), conf=5.0, pop_weight=1.0):
        self.baseline, self.content, self.knn, self.svd = baseline, content, knn, svd
        self.weights, self.conf, self.pop_weight = tuple(weights), float(conf), float(pop_weight)

    # ------------------------------------------------------------------ scoring
    def components(self, items, ratings, candidates, parts=("cb", "knn", "svd")) -> dict:
        """Baseline and each model's residual for ``candidates`` given a user's ratings."""
        items = np.asarray(items, dtype=int)
        candidates = np.asarray(candidates, dtype=int)
        b = self.baseline
        b_u, d = b.deviations(items, np.asarray(ratings, dtype=float))
        comp = {
            "base": b.mu + b_u + b.b_i[candidates],
            "b_i": b.b_i[candidates],
            "n_item": b.n_item[candidates],
        }
        for name, model in (("cb", self.content), ("knn", self.knn), ("svd", self.svd)):
            if name in parts and model is not None:
                comp[name] = model.residual(items, d, candidates)
            else:
                comp[name] = np.zeros(len(candidates))
        return comp

    def predict(self, items, ratings, candidates, mode="hybrid", weights=None, clip=True):
        parts = {"baseline": (), "cb": ("cb",), "knn": ("knn",), "svd": ("svd",)}.get(
            mode, ("cb", "knn", "svd")
        )
        comp = self.components(items, ratings, candidates, parts)
        return combine(comp, mode, weights or self.weights, self.conf, clip)

    # ------------------------------------------------------------ recommending
    def recommend(self, items, ratings, top_n=10, min_ratings=10, allowed=None, weights=None, conf=None, pop_weight=None):
        """Top-N unseen movies for a user profile, with each model's contribution.

        ``pred`` is the ranking score on the rating scale (the predicted rating when pop_weight = 1).
        """
        items = np.asarray(items, dtype=int)
        pool = np.where(self.baseline.n_item >= min_ratings)[0]
        if allowed is not None:
            pool = pool[np.asarray(allowed)[pool]]
        cand = np.setdiff1d(pool, items)
        if len(cand) == 0:
            return pd.DataFrame(columns=["item_idx", "pred", "base", "cb", "knn", "svd"])
        w = weights or self.weights
        conf = self.conf if conf is None else conf
        gamma = self.pop_weight if pop_weight is None else pop_weight
        comp = self.components(items, ratings, cand)
        parts = contributions(comp, w, conf, gamma)
        score = sum(parts.values())
        top = np.argsort(-score)[:top_n]
        out = pd.DataFrame({"item_idx": cand[top], "pred": np.clip(score[top], 0.5, 5.0)})
        for name, v in parts.items():
            out[name] = v[top]
        return out.reset_index(drop=True)

    # ------------------------------------------------------- item-to-item view
    def similar_items(self, item: int, n=10, alpha=0.5, min_ratings=5):
        """Movies most similar to ``item``: alpha*content + (1-alpha)*collaborative."""
        s_cb = self.content.similarity_to_all(item)
        s_cf = np.maximum(self.knn.similarity_to_all(item), 0.0)
        score = alpha * s_cb + (1 - alpha) * s_cf
        mask = self.baseline.n_item >= min_ratings
        mask[item] = False
        score = np.where(mask, score, -np.inf)
        top = np.argsort(-score)[:n]
        return pd.DataFrame(
            {"item_idx": top, "similarity": score[top], "content_sim": s_cb[top], "collab_sim": s_cf[top]}
        )

    # ------------------------------------------------------------ explanations
    def explain(self, items, ratings, item, n=2, like_threshold=4.0):
        """Liked movies that make ``item`` a good pick, by content and by collaborative signal."""
        items = np.asarray(items, dtype=int)
        liked = items[np.asarray(ratings) >= like_threshold]
        out = {}
        if self.content is not None:
            out["content"] = self.content.neighbors(item, liked, n)
        if self.knn is not None:
            out["collab"] = self.knn.neighbors(item, liked, n)
        return out
