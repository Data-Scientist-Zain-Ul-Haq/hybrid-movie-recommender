"""Every user-adjustable setting lives here: defaults, presets, validation and save / load.

Settings are stored in ``st.session_state`` under the keys of :data:`DEFAULTS`
(the sidebar widgets use the same keys), and read back as a :class:`Settings` object.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import streamlit as st

from .theme import ACCENTS, TEXT_SIZES

MAX_RATINGS_CAP = 340            # slider value meaning "no popularity cap"
SORT_OPTIONS = ["Match score", "Newest first", "Oldest first", "Most rated", "Least rated (hidden gems)", "Title A-Z"]
VIEW_OPTIONS = ["Cards", "Table"]
GENRE_MODES = ["Any of", "All of"]
TABLE_COLUMNS = ["Genres", "Baseline", "Content", "Item-KNN", "SVD", "# ratings", "IMDb"]

CHOICES = {
    "sort_by": SORT_OPTIONS,
    "view": VIEW_OPTIONS,
    "genre_mode": GENRE_MODES,
    "accent": list(ACCENTS) + ["Custom"],
    "text_size": list(TEXT_SIZES),
}
RANGES = {  # (low, high) used to clamp imported values
    "top_n": (3, 40), "min_score": (0.0, 5.0), "min_ratings": (1, 100), "max_ratings": (5, MAX_RATINGS_CAP),
    "w_cb": (0.0, 1.0), "w_knn": (0.0, 1.0), "w_svd": (0.0, 1.0), "conf": (0.0, 50.0), "gamma": (0.0, 1.0),
    "cols": (1, 4),
}


def make_defaults(params: dict, year_min: int, year_max: int) -> dict:
    h = params["hybrid"]
    return {
        # recommendations
        "top_n": 10, "sort_by": SORT_OPTIONS[0], "min_score": 0.0,
        # filters
        "genre_inc": [], "genre_exc": [], "genre_mode": GENRE_MODES[0],
        "year_range": (year_min, year_max), "min_ratings": 10, "max_ratings": MAX_RATINGS_CAP, "title_query": "",
        # hybrid model
        "w_cb": float(h["weights"][0]), "w_knn": float(h["weights"][1]), "w_svd": float(h["weights"][2]),
        "conf": float(h["conf"]), "gamma": float(h.get("pop_weight", 1.0)),
        # appearance
        "view": VIEW_OPTIONS[0], "cols": 2, "accent": "Crimson", "accent_custom": "#c0392b",
        "text_size": "Normal", "compact": False, "hide_chrome": False,
        "show_contrib": True, "show_why": True, "table_cols": ["Genres", "Baseline", "Content", "Item-KNN", "SVD", "# ratings", "IMDb"],
    }


def make_presets(defaults: dict) -> dict[str, dict]:
    tuned = {k: defaults[k] for k in ("w_cb", "w_knn", "w_svd", "conf", "gamma")} | {"min_ratings": 10, "max_ratings": MAX_RATINGS_CAP}
    third = {"w_cb": 1 / 3, "w_knn": 1 / 3, "w_svd": 1 / 3, "conf": 5.0}
    return {
        "Tuned: best offline accuracy": tuned,
        "Personalised: follows my taste": {**tuned, **third, "gamma": 0.2},
        "Popular picks: crowd favourites": {**tuned, "gamma": 1.0, "min_ratings": 25},
        "Hidden gems: lesser-known movies": {**tuned, **third, "gamma": 0.0, "min_ratings": 5, "max_ratings": 60},
        "Content-heavy: similar genres/tags": {**tuned, "w_cb": 0.7, "w_knn": 0.15, "w_svd": 0.15, "conf": 15.0, "gamma": 0.2},
    }


def init_state(defaults: dict) -> None:
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("preset", "Tuned: best offline accuracy")
    st.session_state.setdefault("uid", 1)


def apply_preset(presets: dict) -> None:
    """on_change callback of the preset selectbox (runs before the widgets are drawn)."""
    st.session_state.update(presets[st.session_state["preset"]])


def reset_all(defaults: dict, presets: dict) -> None:
    st.session_state.update(defaults)
    st.session_state["preset"] = next(iter(presets))


# ------------------------------------------------------------------ save / load
def export_settings(defaults: dict) -> str:
    out = {}
    for k in defaults:
        v = st.session_state[k]
        out[k] = list(v) if isinstance(v, tuple) else v
    return json.dumps(out, indent=2)


def import_settings(defaults: dict, genres: list[str]) -> None:
    """on_change callback of the file uploader: validate and apply a settings JSON."""
    f = st.session_state.get("settings_upload")
    if f is None:
        return
    try:
        data = json.loads(f.getvalue().decode("utf-8"))
        assert isinstance(data, dict)
    except Exception:
        st.session_state["settings_msg"] = ("error", "That file is not a valid settings JSON.")
        return
    applied = 0
    for k, default in defaults.items():
        if k not in data:
            continue
        v = data[k]
        try:
            if k in CHOICES:
                if v not in CHOICES[k]:
                    continue
            elif k == "year_range":
                lo, hi = sorted(int(x) for x in v)
                v = (max(lo, defaults[k][0]), min(hi, defaults[k][1]))
            elif k in ("genre_inc", "genre_exc"):
                v = [g for g in v if g in genres]
            elif k == "table_cols":
                v = [c for c in v if c in TABLE_COLUMNS]
            elif k == "accent_custom":
                v = str(v)
                if not (len(v) == 7 and v.startswith("#")):
                    continue
            elif k == "title_query":
                v = str(v)[:80]
            elif isinstance(default, bool):
                v = bool(v)
            elif isinstance(default, (int, float)):
                lo, hi = RANGES[k]
                v = min(max(type(default)(v), lo), hi)
            st.session_state[k] = v
            applied += 1
        except Exception:
            continue
    st.session_state["settings_msg"] = ("success", f"Loaded {applied} settings.")


# --------------------------------------------------------------------- reading
@dataclass
class Settings:
    top_n: int
    sort_by: str
    min_score: float
    genre_inc: list
    genre_exc: list
    genre_mode: str
    year_range: tuple
    min_ratings: int
    max_ratings: int
    title_query: str
    weights: tuple
    conf: float
    gamma: float
    view: str
    cols: int
    accent: str
    text_size: str
    compact: bool
    hide_chrome: bool
    show_contrib: bool
    show_why: bool
    table_cols: list

    @property
    def accent_hex(self) -> str:
        return st.session_state["accent_custom"] if self.accent == "Custom" else ACCENTS[self.accent]


def read_settings(tuned_weights) -> Settings:
    s = st.session_state
    raw = np.array([s["w_cb"], s["w_knn"], s["w_svd"]], dtype=float)
    weights = tuple(raw / raw.sum()) if raw.sum() > 0 else tuple(tuned_weights)
    return Settings(
        top_n=int(s["top_n"]), sort_by=s["sort_by"], min_score=float(s["min_score"]),
        genre_inc=list(s["genre_inc"]), genre_exc=list(s["genre_exc"]), genre_mode=s["genre_mode"],
        year_range=tuple(s["year_range"]), min_ratings=int(s["min_ratings"]), max_ratings=int(s["max_ratings"]),
        title_query=s["title_query"], weights=weights, conf=float(s["conf"]), gamma=float(s["gamma"]),
        view=s["view"], cols=int(s["cols"]), accent=s["accent"], text_size=s["text_size"],
        compact=bool(s["compact"]), hide_chrome=bool(s["hide_chrome"]),
        show_contrib=bool(s["show_contrib"]), show_why=bool(s["show_why"]), table_cols=list(s["table_cols"]),
    )
