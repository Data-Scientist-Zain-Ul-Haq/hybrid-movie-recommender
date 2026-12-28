"""Loading, cleaning and splitting the MovieLens data."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DATA_RAW

_ARTICLE = re.compile(r"^(?P<main>.*?), (?P<art>The|A|An)(?P<rest>\s*\(.*\))?$")
_YEAR = re.compile(r"\((\d{4})\)\s*$")


def load_raw(raw_dir=DATA_RAW):
    """Return the four raw MovieLens tables: ratings, movies, tags, links."""
    ratings = pd.read_csv(raw_dir / "ratings.csv")
    movies = pd.read_csv(raw_dir / "movies.csv")
    tags = pd.read_csv(raw_dir / "tags.csv")
    links = pd.read_csv(raw_dir / "links.csv", dtype={"imdbId": str})
    return ratings, movies, tags, links


def clean_title(raw: str) -> tuple[str, float]:
    """'Matrix, The (1999)' -> ('The Matrix', 1999)."""
    m = _YEAR.search(raw)
    year = float(m.group(1)) if m else np.nan
    title = raw[: m.start()].strip() if m else raw.strip()
    a = _ARTICLE.match(title)
    if a:
        title = f"{a['art']} {a['main']}{a['rest'] or ''}"
    return title, year


@dataclass
class IndexMaps:
    """Contiguous integer indices for users and movies (needed for matrices)."""
    user_ids: np.ndarray
    movie_ids: np.ndarray

    def __post_init__(self):
        self.user_to_idx = {u: i for i, u in enumerate(self.user_ids)}
        self.movie_to_idx = {m: i for i, m in enumerate(self.movie_ids)}

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.movie_ids)


def prepare_movies(movies: pd.DataFrame, tags: pd.DataFrame, links: pd.DataFrame | None = None):
    """Clean the movie table and attach genres list, tag text and IMDb id.

    Returns ``(movies_clean, IndexMaps-without-users)``. Row ``i`` of the returned
    table is movie index ``i`` everywhere else in the project.
    """
    m = movies.sort_values("movieId").reset_index(drop=True).copy()
    parsed = m["title"].map(clean_title)
    m["raw_title"] = m["title"]
    m["title"] = parsed.map(lambda t: t[0])
    m["year"] = parsed.map(lambda t: t[1])
    m["genres_list"] = m["genres"].map(
        lambda g: [] if g == "(no genres listed)" else g.split("|")
    )

    t = tags.copy()
    t["tag"] = (
        t["tag"].astype(str).str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True).str.strip()
    )
    t = t[t["tag"] != ""]
    tag_text = t.groupby("movieId")["tag"].apply(" ".join)
    m["tag_text"] = m["movieId"].map(tag_text).fillna("")

    if links is not None:
        m = m.merge(links[["movieId", "imdbId"]], on="movieId", how="left")
    m["movie_idx"] = np.arange(len(m))
    return m


def build_maps(ratings: pd.DataFrame, movies: pd.DataFrame) -> IndexMaps:
    return IndexMaps(
        user_ids=np.sort(ratings["userId"].unique()),
        movie_ids=movies.sort_values("movieId")["movieId"].to_numpy(),
    )


def add_indices(ratings: pd.DataFrame, maps: IndexMaps) -> pd.DataFrame:
    r = ratings.copy()
    r["user_idx"] = r["userId"].map(maps.user_to_idx).astype(int)
    r["item_idx"] = r["movieId"].map(maps.movie_to_idx).astype(int)
    return r


def split_per_user(df: pd.DataFrame, test_frac: float, seed: int):
    """Hold out ``test_frac`` of *every user's* ratings (random, reproducible)."""
    df = df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(df), dtype=bool)
    for idx in df.groupby("userId").indices.values():
        n_test = max(1, int(round(len(idx) * test_frac)))
        is_test[rng.choice(idx, n_test, replace=False)] = True
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def build_profiles(df: pd.DataFrame) -> dict:
    """{userId: (item_idx array, rating array)} - a user's known ratings."""
    return {
        u: (g["item_idx"].to_numpy(), g["rating"].to_numpy(dtype=float))
        for u, g in df.groupby("userId")
    }


def load_splits(processed_dir=None) -> dict:
    """Load the train/validation/test CSVs written by notebook 02."""
    from .config import DATA_PROCESSED

    processed_dir = processed_dir or DATA_PROCESSED
    return {
        name: pd.read_csv(processed_dir / f"{name}.csv")
        for name in ("train_fit", "val", "train", "test")
    }
