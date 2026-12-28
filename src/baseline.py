"""Bias baseline: global mean + movie bias + user bias.

Every other model in this project predicts the *residual* on top of this
baseline, i.e. how much a user's rating deviates from what the biases alone
would predict. That is what lets the hybrid add the models together cleanly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class BaselineModel:
    def __init__(self, reg_item: float = 10.0, reg_user: float = 5.0):
        self.reg_item = reg_item
        self.reg_user = reg_user

    def fit(self, df: pd.DataFrame, n_users: int, n_items: int) -> "BaselineModel":
        self.mu = float(df["rating"].mean())
        item = df["item_idx"].to_numpy()
        user = df["user_idx"].to_numpy()
        r = df["rating"].to_numpy(dtype=float)

        self.n_item = np.bincount(item, minlength=n_items).astype(float)
        s_item = np.bincount(item, weights=r - self.mu, minlength=n_items)
        self.b_i = s_item / (self.n_item + self.reg_item)  # shrunk movie bias

        n_user = np.bincount(user, minlength=n_users).astype(float)
        s_user = np.bincount(user, weights=r - self.mu - self.b_i[item], minlength=n_users)
        self.b_u = s_user / (n_user + self.reg_user)       # shrunk user bias
        return self

    def deviations(self, items: np.ndarray, ratings: np.ndarray):
        """For any user profile: (user bias, residuals of their known ratings)."""
        if len(items) == 0:
            return 0.0, np.zeros(0)
        b_u = float((ratings - self.mu - self.b_i[items]).sum() / (len(items) + self.reg_user))
        d = ratings - (self.mu + b_u + self.b_i[items])
        return b_u, d

    def predict_pairs(self, df: pd.DataFrame) -> np.ndarray:
        return self.mu + self.b_u[df["user_idx"].to_numpy()] + self.b_i[df["item_idx"].to_numpy()]
