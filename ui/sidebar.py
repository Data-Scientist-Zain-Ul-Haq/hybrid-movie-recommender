"""The control panel in the sidebar."""
from __future__ import annotations

import streamlit as st

from . import settings as S
from .settings import MAX_RATINGS_CAP, Settings


def render_sidebar(meta, defaults: dict, presets: dict) -> Settings:
    with st.sidebar:
        st.markdown("## ⚙️ Control panel")
        st.selectbox(
            "Quick preset", list(presets), key="preset", on_change=S.apply_preset, args=(presets,),
            help="Applies a ready-made combination of model weights and popularity limits. You can fine-tune everything below afterwards.",
        )

        with st.expander("🎛️ Recommendations", expanded=True):
            st.slider("How many recommendations", 3, 40, key="top_n")
            st.selectbox("Sort the list by", S.SORT_OPTIONS, key="sort_by",
                         help="Only re-orders the movies already chosen by match score.")
            st.slider("Minimum match score", 0.0, 5.0, step=0.1, key="min_score",
                      help="Hide movies whose match score is below this value (0 = show everything).")

        with st.expander("🔎 Filters"):
            st.multiselect("Include genres", meta.genre_names, key="genre_inc")
            st.radio("Include rule", S.GENRE_MODES, key="genre_mode", horizontal=True)
            st.multiselect("Exclude genres", meta.genre_names, key="genre_exc")
            st.slider("Release year", meta.year_min, meta.year_max, key="year_range")
            st.slider("At least N ratings (popularity floor)", 1, 100, key="min_ratings",
                      help="Movies with very few ratings are rarely recommended. Lower it to let the content model work on rare movies.")
            st.slider("At most N ratings (popularity cap)", 5, MAX_RATINGS_CAP, key="max_ratings",
                      help=f"{MAX_RATINGS_CAP} = no cap. Lower it to find hidden gems.")
            st.text_input("Title contains", key="title_query", max_chars=80, placeholder="e.g. star, love, the")

        with st.expander("🧠 Hybrid model"):
            st.caption("Weights are normalised so they always add up to 1.")
            st.slider("Content-based (TF-IDF)", 0.0, 1.0, step=0.05, key="w_cb")
            st.slider("Collaborative: item-KNN", 0.0, 1.0, step=0.05, key="w_knn")
            st.slider("Collaborative: SVD", 0.0, 1.0, step=0.05, key="w_svd")
            st.slider("Confidence (conf)", 0.0, 50.0, step=1.0, key="conf",
                      help="A movie with n ratings gets collaborative weight n / (n + conf); the rest goes to the content model.")
            st.slider("Popularity weight (gamma)", 0.0, 1.0, step=0.05, key="gamma",
                      help="1 = plain predicted rating. Lower = more weight on your personal taste, less on what everybody likes.")

        with st.expander("🎨 Appearance"):
            st.radio("Show recommendations as", S.VIEW_OPTIONS, key="view", horizontal=True)
            if st.session_state["view"] == "Cards":
                st.slider("Cards per row", 1, 4, key="cols")
                st.toggle("Show model-contribution bar", key="show_contrib")
                st.toggle("Show 'because ...' explanation", key="show_why")
            else:
                st.multiselect("Table columns", S.TABLE_COLUMNS, key="table_cols")
            st.selectbox("Accent colour", S.CHOICES["accent"], key="accent")
            if st.session_state["accent"] == "Custom":
                st.color_picker("Pick a colour", key="accent_custom")
            st.select_slider("Text size", list(S.TEXT_SIZES), key="text_size")
            st.toggle("Compact layout", key="compact")
            st.toggle("Hide Streamlit menu and footer", key="hide_chrome")
            st.caption("Dark mode: open the ⋮ menu (top right) → Settings → Theme.")

        with st.expander("💾 Save / load settings"):
            st.download_button("Download my settings", S.export_settings(defaults), "recommender_settings.json", "application/json")
            st.file_uploader("Load settings (.json)", type="json", key="settings_upload",
                             on_change=S.import_settings, args=(defaults, meta.genre_names))
            msg = st.session_state.pop("settings_msg", None)
            if msg:
                getattr(st, msg[0])(msg[1])
            st.button("Reset everything", on_click=S.reset_all, args=(defaults, presets), width="stretch")

    return S.read_settings((defaults["w_cb"], defaults["w_knn"], defaults["w_svd"]))
