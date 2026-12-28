"""Content features: TF-IDF over genres and user tags, plus release decade."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, normalize


def _genre_doc(genres: list[str]) -> str:
    return " ".join(g.lower().replace("-", "").replace(" ", "_").replace("(", "").replace(")", "") for g in genres)


def build_content_matrix(
    movies: pd.DataFrame,
    w_genre: float = 1.0,
    w_tag: float = 0.6,
    w_year: float = 0.2,
    min_df_tags: int = 2,
):
    """Return ``(X, parts)``: an L2-normalised sparse movie x feature matrix.

    Three blocks are stacked, each L2-normalised and scaled by its weight:
      * genres      - TF-IDF over genre tokens
      * tags        - TF-IDF over the words users attached to the movie
      * decade      - one-hot release decade
    Cosine similarity between two rows of X is the content similarity.
    """
    genre_docs = movies["genres_list"].map(_genre_doc)
    gv = TfidfVectorizer(token_pattern=r"[a-z0-9_]+", lowercase=False)
    G = gv.fit_transform(genre_docs)

    tv = TfidfVectorizer(
        stop_words="english", min_df=min_df_tags, max_df=0.5, sublinear_tf=True
    )
    T = tv.fit_transform(movies["tag_text"])

    decade = (movies["year"] // 10 * 10).map(lambda y: "unknown" if np.isnan(y) else str(int(y)))
    enc = OneHotEncoder(handle_unknown="ignore")
    Y = enc.fit_transform(decade.to_numpy().reshape(-1, 1))

    X = sparse.hstack([w_genre * G, w_tag * T, w_year * Y]).tocsr().astype(np.float32)
    X = normalize(X)  # rows with no features stay all-zero
    parts = {"genre_vectorizer": gv, "tag_vectorizer": tv, "decade_encoder": enc}
    return X, parts
