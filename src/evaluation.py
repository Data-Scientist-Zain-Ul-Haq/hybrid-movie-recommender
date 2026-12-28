"""Offline evaluation: rating-prediction error and top-N ranking quality."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import RELEVANT_THRESHOLD, TOP_K
from .hybrid import combine


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def collect_components(system, profiles: dict, target: pd.DataFrame, parts=("cb", "knn", "svd")) -> dict:
    """Components for every (user, movie) row of ``target``, using only the user's *known* ratings.

    Returned arrays are aligned with ``target``'s rows, so different weightings
    can be tried afterwards without recomputing anything.
    """
    keys = ["base", "b_i", "n_item", "cb", "knn", "svd"]
    out = {k: np.zeros(len(target)) for k in keys}
    for _, rows in target.groupby("userId").indices.items():
        sub = target.iloc[rows]
        u = sub["userId"].iloc[0]
        items, ratings = profiles[u]
        comp = system.components(items, ratings, sub["item_idx"].to_numpy(), parts)
        for k in keys:
            out[k][rows] = comp[k]
    out["actual"] = target["rating"].to_numpy(dtype=float)
    return out


def rating_scores(comp: dict, mode: str, weights, conf: float) -> dict:
    pred = combine(comp, mode, weights, conf)
    return {"RMSE": rmse(comp["actual"], pred), "MAE": mae(comp["actual"], pred)}


@dataclass
class RankingCache:
    """Per-user candidate lists and model components, computed once and re-scored many times."""
    entries: list          # (candidate item idx, relevant mask, components)
    b_i: np.ndarray        # movie biases (the non-personalised "popularity" score)
    pool_size: int


def build_ranking_cache(
    system,
    profiles: dict,
    target: pd.DataFrame,
    threshold: float = RELEVANT_THRESHOLD,
    min_ratings: int = 10,
) -> RankingCache:
    """For every user: rank candidates = movies with >= ``min_ratings`` training ratings the user
    has not rated. Held-out ratings >= ``threshold`` (that are in the pool) are the relevant items."""
    pool = np.where(system.baseline.n_item >= min_ratings)[0]
    entries = []
    for u, g in target.groupby("userId"):
        items, ratings = profiles[u]
        cand = np.setdiff1d(pool, items)
        rel = np.isin(cand, g.loc[g["rating"] >= threshold, "item_idx"].to_numpy())
        if not rel.any():
            continue
        entries.append((cand, rel, system.components(items, ratings, cand)))
    return RankingCache(entries, system.baseline.b_i, len(pool))


def _scores(cand, comp, mode, weights, conf, b_i, pop_weight=1.0):
    if mode == "baseline":                 # non-personalised: best-rated movies first
        return b_i[cand]
    return combine(comp, mode, weights, conf, clip=False, pop_weight=pop_weight)


def ranking_from_cache(cache: RankingCache, mode: str, weights=None, conf: float = 5.0, k: int = TOP_K, pop_weight: float = 1.0) -> dict:
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    p, r, n, hit, recs = [], [], [], [], set()
    for cand, rel, comp in cache.entries:
        score = _scores(cand, comp, mode, weights, conf, cache.b_i, pop_weight)
        top = np.argpartition(-score, k)[:k]
        top = top[np.argsort(-score[top])]
        hits = rel[top].astype(float)
        n_rel = int(rel.sum())
        p.append(hits.sum() / k)
        r.append(hits.sum() / n_rel)
        n.append((hits * discount).sum() / discount[: min(k, n_rel)].sum())
        hit.append(float(hits.sum() > 0))
        recs.update(cand[top].tolist())
    return {
        f"Precision@{k}": float(np.mean(p)),
        f"Recall@{k}": float(np.mean(r)),
        f"NDCG@{k}": float(np.mean(n)),
        f"HitRate@{k}": float(np.mean(hit)),
        "Coverage": len(recs) / cache.pool_size,
    }


def ranking_metrics(
    system,
    profiles: dict,
    test: pd.DataFrame,
    modes=("baseline", "cb", "knn", "svd", "hybrid"),
    k: int = TOP_K,
    threshold: float = RELEVANT_THRESHOLD,
    min_ratings: int = 10,
    pop_weights: dict | None = None,
) -> pd.DataFrame:
    """Precision/Recall/NDCG@k, hit-rate and catalogue coverage per model.

    "baseline" ranks by movie bias only, i.e. a non-personalised "best rated" list.
    ``pop_weights`` optionally gives each model its own popularity weight (default 1).
    """
    pw = pop_weights or {}
    cache = build_ranking_cache(system, profiles, test, threshold, min_ratings)
    rows = {m: ranking_from_cache(cache, m, system.weights, system.conf, k, pw.get(m, 1.0)) for m in modes}
    return pd.DataFrame(rows).T.rename_axis("model")
