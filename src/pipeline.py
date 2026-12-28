"""One place that wires data, features and models together.

Both the notebooks and the Streamlit app call :func:`build_system`, so what is
evaluated in the notebooks is exactly what is demoed in the app.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .baseline import BaselineModel
from .collaborative import ItemKNNRecommender, SVDRecommender
from .config import load_params
from .content_based import ContentBasedRecommender
from .data import IndexMaps, add_indices, build_maps, load_raw, prepare_movies
from .features import build_content_matrix
from .hybrid import HybridRecommender


@dataclass
class Dataset:
    ratings: pd.DataFrame   # with user_idx / item_idx columns
    movies: pd.DataFrame    # row i == movie index i
    maps: IndexMaps


def load_dataset() -> Dataset:
    ratings, movies, tags, links = load_raw()
    movies = prepare_movies(movies, tags, links)
    maps = build_maps(ratings, movies)
    return Dataset(add_indices(ratings, maps), movies, maps)


def build_system(train: pd.DataFrame, data: Dataset, params: dict | None = None, which=("cb", "knn", "svd")):
    """Fit the baseline and the requested models on ``train`` and return a HybridRecommender."""
    p = params or load_params()
    n_users, n_items = data.maps.n_users, data.maps.n_items

    baseline = BaselineModel(**p["baseline"]).fit(train, n_users, n_items)

    content = knn = svd = None
    if "cb" in which:
        c = p["content"]
        X, _ = build_content_matrix(data.movies, c["w_genre"], c["w_tag"], c["w_year"])
        content = ContentBasedRecommender(X, k=c["k"], shrink=c["shrink"])
    if "knn" in which:
        knn = ItemKNNRecommender(**p["knn"]).fit(train, n_users, n_items)
    if "svd" in which:
        svd = SVDRecommender(**p["svd"]).fit(train, n_users, n_items, baseline)

    h = p["hybrid"]
    return HybridRecommender(baseline, content, knn, svd, weights=h["weights"], conf=h["conf"], pop_weight=h.get("pop_weight", 1.0))
