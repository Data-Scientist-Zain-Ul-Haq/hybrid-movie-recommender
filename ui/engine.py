"""Data / model layer for the app: loading, filtering and producing recommendations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.data import build_profiles
from src.pipeline import build_system, load_dataset

from .settings import MAX_RATINGS_CAP, Settings


@dataclass
class Meta:
    """Pre-computed, read-only lookup tables used by filters and displays."""
    movies: pd.DataFrame
    genre_names: list
    genre_index: dict
    genre_matrix: np.ndarray      # (n_items, n_genres) bool
    years: np.ndarray
    n_ratings: np.ndarray
    title_lower: np.ndarray
    label_to_idx: dict
    year_min: int
    year_max: int
    n_users: int
    user_ids: np.ndarray
    n_ratings_total: int


@st.cache_resource(show_spinner="Loading MovieLens and training the models (a few seconds)...")
def load_system():
    data = load_dataset()
    params = config.load_params()
    system = build_system(data.ratings, data, params)
    profiles = build_profiles(data.ratings)

    movies = data.movies.copy()
    movies["n_ratings"] = system.baseline.n_item.astype(int)
    label = movies["title"] + " (" + movies["year"].fillna(0).astype(int).astype(str) + ")"
    movies["label"] = label.str.replace(r" \(0\)$", "", regex=True)

    genre_names = sorted({g for gl in movies["genres_list"] for g in gl})
    gi = {g: i for i, g in enumerate(genre_names)}
    gm = np.zeros((len(movies), len(genre_names)), dtype=bool)
    for row, gl in enumerate(movies["genres_list"]):
        for g in gl:
            gm[row, gi[g]] = True

    years = movies["year"].to_numpy(dtype=float)
    meta = Meta(
        movies=movies, genre_names=genre_names, genre_index=gi, genre_matrix=gm, years=years,
        n_ratings=movies["n_ratings"].to_numpy(), title_lower=movies["title"].str.lower().to_numpy(),
        label_to_idx=dict(zip(movies["label"], movies["movie_idx"])),
        year_min=int(np.nanmin(years)), year_max=int(np.nanmax(years)),
        n_users=data.maps.n_users, user_ids=data.maps.user_ids, n_ratings_total=len(data.ratings),
    )
    return data, system, profiles, params, meta


def build_mask(meta: Meta, s: Settings) -> np.ndarray:
    """Boolean mask over all movies: which ones the user allows to be recommended."""
    m = np.ones(len(meta.movies), dtype=bool)
    if s.max_ratings < MAX_RATINGS_CAP:
        m &= meta.n_ratings <= s.max_ratings
    if s.genre_inc:
        sub = meta.genre_matrix[:, [meta.genre_index[g] for g in s.genre_inc]]
        m &= sub.all(axis=1) if s.genre_mode == "All of" else sub.any(axis=1)
    if s.genre_exc:
        m &= ~meta.genre_matrix[:, [meta.genre_index[g] for g in s.genre_exc]].any(axis=1)
    if tuple(s.year_range) != (meta.year_min, meta.year_max):
        m &= (meta.years >= s.year_range[0]) & (meta.years <= s.year_range[1])
    q = s.title_query.strip().lower()
    if q:
        m &= np.fromiter((q in t for t in meta.title_lower), dtype=bool, count=len(meta.title_lower))
    return m


_SORTERS = {
    "Newest first": ("year", False),
    "Oldest first": ("year", True),
    "Most rated": ("n_ratings", False),
    "Least rated (hidden gems)": ("n_ratings", True),
    "Title A-Z": ("title", True),
}


def get_recs(system, meta: Meta, s: Settings, items, ratings, top_n=None, weights=None, conf=None, gamma=None, sort=True):
    """Top-N recommendations for a profile, honouring every filter and display setting."""
    raw = system.recommend(
        items, ratings, top_n=400, min_ratings=s.min_ratings, allowed=build_mask(meta, s),
        weights=weights if weights is not None else s.weights,
        conf=s.conf if conf is None else conf,
        pop_weight=s.gamma if gamma is None else gamma,
    )
    if raw.empty:
        return raw
    raw = raw[raw["pred"] >= s.min_score].head(top_n or s.top_n).reset_index(drop=True)
    if raw.empty:
        return raw
    info = meta.movies.loc[raw["item_idx"], ["title", "year", "genres_list", "imdbId", "n_ratings"]].reset_index(drop=True)
    out = pd.concat([raw, info], axis=1)
    out.insert(0, "rank", np.arange(1, len(out) + 1))   # rank by match score
    if sort and s.sort_by in _SORTERS:
        col, asc = _SORTERS[s.sort_by]
        out = out.sort_values(col, ascending=asc, kind="stable", na_position="last").reset_index(drop=True)
    return out


def taste_profile(meta: Meta, items, ratings, threshold=4.0, top=8) -> pd.Series:
    """How many of the user's liked movies (rating >= threshold) belong to each genre."""
    liked = np.asarray(items)[np.asarray(ratings) >= threshold]
    if len(liked) == 0:
        return pd.Series(dtype=float)
    counts = meta.genre_matrix[liked].sum(axis=0)
    s = pd.Series(counts, index=meta.genre_names)
    return s[s > 0].sort_values(ascending=False).head(top)
