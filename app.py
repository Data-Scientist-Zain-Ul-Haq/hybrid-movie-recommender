"""Streamlit demo: Hybrid Movie Recommendation System (MovieLens latest-small).

Run locally:  streamlit run app.py
Layout:       app.py = pages / tabs;  ui/ = settings, theme, components, data layer.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Hybrid Movie Recommender", page_icon="🎬", layout="wide")

from src import config  # noqa: E402
from ui import components as C  # noqa: E402
from ui import settings as S  # noqa: E402
from ui.engine import get_recs, load_system, taste_profile  # noqa: E402
from ui.sidebar import render_sidebar  # noqa: E402
from ui.theme import build_css  # noqa: E402

PRESET_PROFILES = {
    "Sci-Fi / action fan": {
        "The Matrix (1999)": 5.0, "Star Wars: Episode IV - A New Hope (1977)": 5.0, "Alien (1979)": 4.5,
        "Terminator 2: Judgment Day (1991)": 4.5, "Blade Runner (1982)": 4.5, "Inception (2010)": 4.5,
        "Back to the Future (1985)": 4.0, "Titanic (1997)": 2.0,
    },
    "Animation / family fan": {
        "Toy Story (1995)": 5.0, "The Lion King (1994)": 5.0, "Finding Nemo (2003)": 4.5, "Shrek (2001)": 4.5,
        "Aladdin (1992)": 4.5, "Monsters, Inc. (2001)": 4.5, "WALL·E (2008)": 4.5, "Pulp Fiction (1994)": 2.0,
    },
    "Crime / thriller fan": {
        "Pulp Fiction (1994)": 5.0, "Seven (a.k.a. Se7en) (1995)": 5.0, "The Silence of the Lambs (1991)": 5.0,
        "The Godfather (1972)": 5.0, "Fight Club (1999)": 4.5, "The Dark Knight (2008)": 4.5, "Toy Story (1995)": 2.5,
    },
    "Romance / drama fan": {
        "Titanic (1997)": 4.5, "When Harry Met Sally... (1989)": 4.5, "Forrest Gump (1994)": 4.5,
        "Casablanca (1942)": 5.0, "The Notebook (2004)": 4.5, "Pride & Prejudice (2005)": 4.5,
        "Terminator 2: Judgment Day (1991)": 2.0,
    },
}

# ------------------------------------------------------------------ load + settings
data, system, profiles, params, meta = load_system()
defaults = S.make_defaults(params, meta.year_min, meta.year_max)
presets = S.make_presets(defaults)
S.init_state(defaults)
s = render_sidebar(meta, defaults, presets)

st.markdown(f"<style>{build_css(s.accent_hex, s.text_size, s.compact, s.hide_chrome, s.cols)}</style>", unsafe_allow_html=True)
C.hero(meta, s.accent_hex)


def show(recs, items, ratings, key):
    C.render_recs(recs, s, system, meta, items, ratings, key=key)


def new_user_profile():
    """(items, ratings) from the 'new user' tab, or empty arrays."""
    labels = st.session_state.get("new_movies", [])
    idx = [int(meta.label_to_idx[l]) for l in labels if l in meta.label_to_idx]
    rat = [float(st.session_state.get(f"rate_{i}", 4.0)) for i in idx]
    return np.array(idx, dtype=int), np.array(rat, dtype=float)


tab_user, tab_new, tab_cmp, tab_sim, tab_res, tab_about = st.tabs(
    ["For an existing user", "For a new user", "Compare models", "Similar movies", "Model results", "About"]
)

# ------------------------------------------------------------------ tab 1: existing user
with tab_user:
    c1, c2, c3 = st.columns([2, 1, 3])
    uid = c1.number_input("MovieLens user ID", int(meta.user_ids.min()), int(meta.user_ids.max()), step=1, key="uid")
    c2.write("")
    c2.button("🎲 Random user", on_click=lambda: st.session_state.update(uid=int(random.choice(list(meta.user_ids)))))
    items, ratings = profiles[int(uid)]
    m1, m2, m3 = c3.columns(3)
    m1.metric("Movies rated", len(items))
    m2.metric("Average rating", f"{ratings.mean():.2f}")
    m3.metric("Rated 4+ stars", int((ratings >= 4).sum()))

    left, right = st.columns([3, 2])
    with left:
        st.subheader(f"Top {s.top_n} for user {int(uid)}")
    with right:
        C.taste_chart(taste_profile(meta, items, ratings), s.accent_hex)
    with st.expander("This user's top-rated movies"):
        fav = np.argsort(-ratings, kind="stable")[:10]
        favs = meta.movies.loc[items[fav], ["title", "year", "genres"]].reset_index(drop=True)
        favs["rating"] = ratings[fav]
        st.dataframe(favs, hide_index=True, width="stretch")
    show(get_recs(system, meta, s, items, ratings), items, ratings, key="user")

# ------------------------------------------------------------------ tab 2: new user
with tab_new:
    st.subheader("Brand-new user: tell the models what you like")
    st.caption("No account needed. The models build a taste profile from the ratings you enter (user cold-start). "
               "Try the *Personalised* preset in the sidebar for genre-focused lists.")
    options = meta.movies[meta.movies["n_ratings"] >= 15].sort_values("n_ratings", ascending=False)["label"].tolist()

    def load_profile(name):
        preset = {k: v for k, v in PRESET_PROFILES[name].items() if k in meta.label_to_idx}
        st.session_state["new_movies"] = list(preset)
        for label, r in preset.items():
            st.session_state[f"rate_{meta.label_to_idx[label]}"] = r

    def clear_profile():
        st.session_state["new_movies"] = []

    st.write("Quick start:")
    cols = st.columns(len(PRESET_PROFILES) + 1)
    for col, name in zip(cols, PRESET_PROFILES):
        col.button(name, on_click=load_profile, args=(name,), width="stretch")
    cols[-1].button("Clear", on_click=clear_profile, width="stretch")

    chosen = st.multiselect("Movies you have seen (type to search)", options, key="new_movies")
    if chosen:
        grid = st.columns(3)
        for n, label in enumerate(chosen):
            idx = int(meta.label_to_idx[label])
            with grid[n % 3]:
                st.slider(label, 0.5, 5.0, 4.0, 0.5, key=f"rate_{idx}")
    n_items, n_ratings = new_user_profile()
    if len(n_items) == 0:
        st.info("Choose at least one movie, or press a quick-start profile above.")
    else:
        if len(n_items) < 3:
            st.warning("With fewer than 3 ratings the personalisation is weak. Add more movies for better results.")
        left, right = st.columns([3, 2])
        with left:
            st.subheader(f"Top {s.top_n} for you")
        with right:
            C.taste_chart(taste_profile(meta, n_items, n_ratings), s.accent_hex)
        show(get_recs(system, meta, s, n_items, n_ratings), n_items, n_ratings, key="new")
        ratings_csv = pd.DataFrame({"title": [meta.movies.at[i, "label"] for i in n_items], "rating": n_ratings})
        st.download_button("⬇ Save my ratings (CSV)", ratings_csv.to_csv(index=False).encode(), "my_ratings.csv", "text/csv")

# ------------------------------------------------------------------ tab 3: compare models
with tab_cmp:
    st.subheader("Same person, four recommenders")
    st.caption("Each column uses only one model (the hybrid uses your sidebar weights). Filters and gamma from the sidebar apply to all columns.")
    source = st.radio("Whose taste?", ["Existing user", "My new-user profile"], horizontal=True)
    n_cmp = st.slider("List length", 5, 15, 8, key="cmp_n")
    if source == "Existing user":
        cmp_uid = st.number_input("User ID", int(meta.user_ids.min()), int(meta.user_ids.max()), 1, key="cmp_uid")
        c_items, c_ratings = profiles[int(cmp_uid)]
    else:
        c_items, c_ratings = new_user_profile()
    if len(c_items) == 0:
        st.info("Build a profile in the *For a new user* tab first.")
    else:
        runs = {
            "Content-based": dict(weights=(1.0, 0.0, 0.0), conf=0.0),
            "Item-KNN": dict(weights=(0.0, 1.0, 0.0), conf=0.0),
            "SVD": dict(weights=(0.0, 0.0, 1.0), conf=0.0),
            "Hybrid": dict(weights=s.weights, conf=s.conf),
        }
        results = {name: get_recs(system, meta, s, c_items, c_ratings, top_n=n_cmp, sort=False, **kw) for name, kw in runs.items()}
        cols = st.columns(4)
        for col, (name, r) in zip(cols, results.items()):
            with col:
                st.markdown(f"**{name}**")
                if r.empty:
                    st.caption("nothing matches the filters")
                else:
                    st.dataframe(pd.DataFrame({"Title": r["rank"].astype(str) + ". " + r["title"], "Score": r["pred"].round(2)}),
                                 hide_index=True, width="stretch")
        hyb = set(results["Hybrid"]["item_idx"]) if not results["Hybrid"].empty else set()
        overlap = pd.DataFrame(
            {"Share of its list that the hybrid also recommends": {
                n: (len(set(r["item_idx"]) & hyb) / max(len(r), 1)) for n, r in results.items() if n != "Hybrid"}}
        )
        st.markdown("**How different are the lists?**")
        st.dataframe(overlap.style.format("{:.0%}"), width="stretch")
        st.caption("A single model is run on its own, so movies with very few ratings are not handed to the content model here.")

# ------------------------------------------------------------------ tab 4: similar movies
with tab_sim:
    st.subheader("Movies similar to ...")
    pool = meta.movies[meta.movies["n_ratings"] >= 5].sort_values("n_ratings", ascending=False)["label"].tolist()
    pick = st.selectbox("Pick a movie (type to search)", pool, index=pool.index("Toy Story (1995)") if "Toy Story (1995)" in pool else 0)
    a1, a2 = st.columns(2)
    alpha = a1.slider("Hybrid similarity: content share (the rest is collaborative)", 0.0, 1.0, 0.5, 0.05)
    n_sim = a2.slider("How many similar movies", 5, 20, 8)
    item = int(meta.label_to_idx[pick])
    st.caption(f"Genres: {meta.movies.at[item, 'genres'].replace('|', ', ')} · {meta.movies.at[item, 'n_ratings']} ratings")

    def sim_table(a):
        r = system.similar_items(item, n=n_sim, alpha=a, min_ratings=5)
        info = meta.movies.loc[r["item_idx"], ["title", "year", "genres"]].reset_index(drop=True)
        return pd.DataFrame({"Title": info["title"], "Year": info["year"].astype("Int64"),
                             "Genres": info["genres"].str.replace("|", ", ", regex=False), "Similarity": r["similarity"].round(3).to_numpy()})

    for col, title, a in zip(st.columns(3), ("Content only", f"Hybrid (content {alpha:.2f})", "Collaborative only"), (1.0, alpha, 0.0)):
        with col:
            st.markdown(f"**{title}**")
            st.dataframe(sim_table(a), hide_index=True, width="stretch")
    st.caption("Content similarity finds movies that look alike; collaborative similarity finds movies the same audience rates alike.")

# ------------------------------------------------------------------ tab 5: results
with tab_res:
    st.subheader("Offline evaluation on held-out ratings")
    path = config.REPORTS_DIR / "results.csv"
    if not path.exists():
        st.info("Run notebook 05 to generate reports/results.csv.")
    else:
        res = pd.read_csv(path, index_col=0)
        st.caption("80/20 per-user split; the test set was untouched during tuning. RMSE and MAE: lower is better; the others: higher is better.")
        low = [c for c in ("RMSE", "MAE") if c in res.columns]
        high = [c for c in res.columns if c not in low + ["gamma", "Coverage"]]
        st.dataframe(res.style.format("{:.3f}").highlight_min(subset=low, color="#c9f0d4").highlight_max(subset=high, color="#c9f0d4"), width="stretch")
        st.markdown(
            "- **Rating prediction:** the hybrid has the lowest error.\n"
            "- **Top-10 ranking:** best precision, NDCG and hit-rate; SVD is marginally ahead on recall. Margins over SVD are small.\n"
            "- **Cold start:** for movies without any rating only the content model (and so the hybrid) improves on the baseline.\n"
            "- **Popularity vs personalisation:** lowering gamma gives more personal lists but lowers offline accuracy for every model."
        )
        st.download_button("⬇ Download results.csv", res.to_csv().encode(), "results.csv", "text/csv")
    gallery = [("final_comparison.png", "Model comparison on the test set"),
               ("cold_start_items.png", "Cold-start movies: error vs. number of ratings of the movie"),
               ("cold_start_users.png", "Cold-start users: error vs. number of ratings the user gave"),
               ("popularity_weight_test.png", "Test NDCG@10 vs popularity weight gamma"),
               ("hybrid_tuning.png", "Hybrid tuning on the validation set")]
    figs = [(f, c) for f, c in gallery if (config.FIGURES_DIR / f).exists()]
    for row in range(0, len(figs), 2):
        for col, (f, c) in zip(st.columns(2), figs[row : row + 2]):
            col.image(str(config.FIGURES_DIR / f), caption=c)
    with st.expander("Tuned hyper-parameters (models/config.json)"):
        st.json(params)

# ------------------------------------------------------------------ tab 6: about
with tab_about:
    st.subheader("How it works")
    st.markdown(
        """
**Dataset.** MovieLens *latest-small* (GroupLens Research): 100,836 ratings by 610 users on 9,742 movies, plus genres and free-text tags.

**Pipeline**
1. *Bias baseline* - global mean + movie bias + user bias. Every model predicts the **residual** on top of it.
2. *Content-based* - TF-IDF vectors of genres, tags and release decade; **cosine similarity** and **k-nearest neighbours** over the movies a user rated.
3. *Collaborative, item-KNN* - adjusted-cosine similarity between movies from the rating matrix, with significance shrinkage.
4. *Collaborative, SVD* - truncated SVD of the residual matrix; a user (even a brand-new one) is projected on the latent factors with ridge regression.
5. *Weighted hybrid* - `baseline + w_cb·CB + c·(w_knn·KNN + w_svd·SVD) + (1 − c)(w_knn + w_svd)·CB`, with `c = n / (n + conf)` from the number of ratings `n` of the movie, so movies with few ratings lean on the content model (item cold-start).
6. *Popularity weight γ* - when ordering a top-N list the movie's overall rating level is multiplied by γ (1 = plain predicted rating).

**Using the app.** Everything in the sidebar is live: presets, filters (genres, years, popularity), hybrid weights, appearance (cards or table, accent colour, text size) and a save/load of all settings as JSON.

**Limitations.** Small dataset, content limited to genres/tags/decade, offline metrics only, and a brand-new user with only a few ratings is hard for every model.

**Credit.** F. M. Harper and J. A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), 2015.
        """
    )
