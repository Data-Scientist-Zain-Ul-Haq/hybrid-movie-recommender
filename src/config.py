"""Project-wide paths, constants and tunable hyper-parameters.

Hyper-parameters live in ``models/config.json``. Each notebook tunes its own
section and saves it with :func:`update_params`; the Streamlit app simply reads
the result with :func:`load_params`.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CONFIG_PATH = MODELS_DIR / "config.json"

RANDOM_STATE = 42
RELEVANT_THRESHOLD = 4.0       # a held-out rating >= 4 counts as "relevant"
TOP_K = 10                     # list length for ranking metrics
MIN_RATINGS_TO_RECOMMEND = 10  # only recommend movies with >= this many ratings

DEFAULT_PARAMS: dict[str, dict] = {
    "baseline": {"reg_item": 10.0, "reg_user": 5.0},
    "content": {"w_genre": 1.0, "w_tag": 0.6, "w_year": 0.2, "k": 30, "shrink": 1.0},
    "knn": {"k": 40, "beta": 10.0, "shrink": 1.0},
    "svd": {"k": 30, "reg": 0.1},
    # weights = (content, item-KNN, SVD); conf = ratings needed before CF is trusted;
    # pop_weight = how much the movie bias counts when ordering a top-N list (1 = plain predicted rating)
    "hybrid": {"weights": [0.34, 0.33, 0.33], "conf": 5.0, "pop_weight": 1.0},
}


def load_params() -> dict[str, dict]:
    """Defaults, overridden section by section with whatever is saved on disk."""
    params = copy.deepcopy(DEFAULT_PARAMS)
    if CONFIG_PATH.exists():
        saved = json.loads(CONFIG_PATH.read_text())
        for section, values in saved.items():
            params.setdefault(section, {}).update(values)
    return params


def update_params(section: str, values: dict) -> dict[str, dict]:
    """Merge ``values`` into one section of ``models/config.json`` and save."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    params = load_params()
    params[section].update(values)
    CONFIG_PATH.write_text(json.dumps(params, indent=2))
    return params
