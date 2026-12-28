"""Fast sanity tests. Run from the project root:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import build_profiles, clean_title, split_per_user  # noqa: E402
from src.evaluation import collect_components, rmse  # noqa: E402
from src.hybrid import combine, contributions  # noqa: E402
from src.pipeline import build_system, load_dataset  # noqa: E402


@pytest.fixture(scope="module")
def world():
    data = load_dataset()
    train, test = split_per_user(data.ratings, 0.2, 42)
    return data, train, test, build_system(train, data)


def test_clean_title():
    assert clean_title("Matrix, The (1999)") == ("The Matrix", 1999.0)
    assert clean_title("Toy Story (1995)") == ("Toy Story", 1995.0)


def test_split_has_no_overlap_and_covers_every_user(world):
    data, train, test, _ = world
    assert not set(zip(train.userId, train.movieId)) & set(zip(test.userId, test.movieId))
    assert len(train) + len(test) == len(data.ratings)
    assert set(test.userId) == set(train.userId)


def test_hybrid_beats_bias_baseline_on_held_out_ratings(world):
    _, train, test, system = world
    comp = collect_components(system, build_profiles(train), test)
    base = rmse(comp["actual"], combine(comp, "baseline", system.weights, system.conf))
    hyb = rmse(comp["actual"], combine(comp, "hybrid", system.weights, system.conf))
    assert hyb < base


def test_contributions_sum_to_the_prediction(world):
    _, train, test, system = world
    items, ratings = build_profiles(train)[1]
    comp = system.components(items, ratings, np.arange(50))
    parts = contributions(comp, system.weights, system.conf, 0.5)
    assert np.allclose(sum(parts.values()), combine(comp, "hybrid", system.weights, system.conf, clip=False, pop_weight=0.5))


def test_unrated_movie_falls_back_to_content_model(world):
    """A movie with no training ratings gets zero collaborative weight."""
    _, train, _, system = world
    items, ratings = build_profiles(train)[1]
    cold = np.where(system.baseline.n_item == 0)[0][:20]
    comp = system.components(items, ratings, cold)
    parts = contributions(comp, (0.2, 0.5, 0.3), 5.0)
    assert np.allclose(parts["knn"], 0) and np.allclose(parts["svd"], 0)
    assert np.allclose(parts["cb"], comp["cb"])  # all weight moved to content


def test_recommend_excludes_seen_movies_and_respects_filters(world):
    data, _, _, system = world
    items, ratings = build_profiles(data.ratings)[1]
    recs = system.recommend(items, ratings, top_n=10, min_ratings=10)
    assert len(recs) == 10 and not set(recs.item_idx) & set(items)
    assert (system.baseline.n_item[recs.item_idx] >= 10).all()


def test_brand_new_user_gets_recommendations(world):
    data, _, _, system = world
    item = int(data.movies.index[data.movies.title == "The Matrix"][0])
    recs = system.recommend(np.array([item]), np.array([5.0]), top_n=5)
    assert len(recs) == 5 and item not in set(recs.item_idx)
