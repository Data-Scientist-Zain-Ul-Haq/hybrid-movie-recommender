"""Reusable display components: header, recommendation cards, table, legends."""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from .theme import MODEL_COLORS

IMDB = "https://www.imdb.com/title/tt{}/"


def hero(meta, accent_hex: str) -> None:
    st.markdown(
        '<div class="hm-hero"><h1>🎬 Hybrid Movie Recommender</h1>'
        "<p>Content-based TF-IDF + item-KNN + SVD, blended into one weighted hybrid. Data mining course project.</p>"
        f'<span class="hm-kpi">{meta.n_ratings_total:,} ratings</span>'
        f'<span class="hm-kpi">{meta.n_users} users</span>'
        f'<span class="hm-kpi">{len(meta.movies):,} movies</span>'
        f'<span class="hm-kpi">{len(meta.genre_names)} genres</span></div>',
        unsafe_allow_html=True,
    )


def model_legend() -> None:
    st.markdown(
        '<div class="hm-legend">'
        f'<span><i style="background:{MODEL_COLORS["cb"]}"></i>Content</span>'
        f'<span><i style="background:{MODEL_COLORS["knn"]}"></i>Item-KNN</span>'
        f'<span><i style="background:{MODEL_COLORS["svd"]}"></i>SVD</span></div>',
        unsafe_allow_html=True,
    )


def why_text(system, meta, items, ratings, item_idx) -> str:
    """One-line explanation (HTML-escaped) of which liked movies point to this recommendation."""
    ex = system.explain(items, ratings, item_idx, n=2)
    parts = []
    c_items, c_sims = ex.get("content", ([], []))
    names = [meta.movies.at[i, "title"] for i, s in zip(c_items, c_sims) if s > 0.25]
    if names:
        parts.append("close in content to " + ", ".join(escape(n) for n in names))
    k_items, k_sims = ex.get("collab", ([], []))
    names = [meta.movies.at[i, "title"] for i, s in zip(k_items, k_sims) if s > 0.05]
    if names:
        parts.append("rated alike by fans of " + ", ".join(escape(n) for n in names))
    return "; ".join(parts) if parts else "a widely liked movie that fits your rating pattern"


def _bar(row) -> str:
    vals = {k: abs(float(row[k])) for k in ("cb", "knn", "svd")}
    total = sum(vals.values())
    if total <= 0:
        return ""
    segs = "".join(
        f'<div title="{name}: {row[k]:+.3f}" style="width:{vals[k] / total * 100:.1f}%;background:{MODEL_COLORS[k]}"></div>'
        for k, name in (("cb", "Content"), ("knn", "Item-KNN"), ("svd", "SVD"))
    )
    return f'<div class="hm-bar">{segs}</div>'


def _card(row, s, why: str | None) -> str:
    title = escape(str(row["title"]))
    if isinstance(row["imdbId"], str):
        title = f'<a href="{IMDB.format(row["imdbId"])}" target="_blank" rel="noopener">{title}</a>'
    year = "" if pd.isna(row["year"]) else f' <span class="hm-year">({int(row["year"])})</span>'
    chips = "".join(f'<span class="hm-chip">{escape(g)}</span>' for g in row["genres_list"])
    bar = _bar(row) if s.show_contrib else ""
    why_html = f'<div class="hm-why">Because it is {why}.</div>' if why else ""
    return (
        '<div class="hm-card">'
        f'<div class="hm-top"><div class="hm-rank">{int(row["rank"])}</div>'
        f'<div class="hm-title">{title}{year}</div>'
        f'<div class="hm-score">{row["pred"]:.2f}<small>match</small></div></div>'
        f'<div class="hm-chips">{chips}</div>'
        f'<div class="hm-meta">{int(row["n_ratings"])} ratings in the dataset</div>{bar}{why_html}</div>'
    )


def render_recs(recs: pd.DataFrame, s, system=None, meta=None, items=None, ratings=None, key="recs") -> None:
    """Show recommendations as cards or a table, plus a CSV download."""
    if recs.empty:
        st.warning("No movies match the current filters. Relax the genre / year / rating-count / minimum-score settings in the sidebar.")
        return
    if s.view == "Cards":
        cards = []
        for _, row in recs.iterrows():
            why = why_text(system, meta, items, ratings, int(row["item_idx"])) if s.show_why else None
            cards.append(_card(row, s, why))
        st.markdown(f'<div class="hm-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
        if s.show_contrib:
            st.caption("Bar under each card = how much each model adjusted the score:")
            model_legend()
    else:
        table = pd.DataFrame(
            {
                "Rank": recs["rank"],
                "Title": recs["title"],
                "Year": recs["year"].astype("Int64"),
                "Score": recs["pred"].round(2),
                "Genres": recs["genres_list"].map(", ".join),
                "Baseline": recs["base"].round(2),
                "Content": recs["cb"].round(3),
                "Item-KNN": recs["knn"].round(3),
                "SVD": recs["svd"].round(3),
                "# ratings": recs["n_ratings"],
                "IMDb": recs["imdbId"].map(lambda i: IMDB.format(i) if isinstance(i, str) else None),
            }
        )
        keep = ["Rank", "Title", "Year", "Score"] + [c for c in table.columns if c in s.table_cols]
        st.dataframe(
            table[keep], hide_index=True, width="stretch",
            column_config={
                "Score": st.column_config.NumberColumn(format="%.2f", help="Match score on the 1-5 rating scale"),
                "IMDb": st.column_config.LinkColumn(display_text="open"),
            },
        )
    export = recs.assign(genres=recs["genres_list"].map("|".join))[
        ["rank", "title", "year", "genres", "pred", "base", "cb", "knn", "svd", "n_ratings"]
    ]
    st.download_button("⬇ Download as CSV", export.to_csv(index=False).encode("utf-8"), f"recommendations_{key}.csv", "text/csv", key=f"dl_{key}")


def taste_chart(series: pd.Series, color: str | None = None) -> None:
    if series.empty:
        st.caption("No liked movies (4+ stars) yet, so there is no taste profile to show.")
        return
    st.markdown("**Taste profile** - genres of the movies rated 4+ stars")
    st.bar_chart(series, horizontal=True, color=color, height=min(60 + 30 * len(series), 320))
