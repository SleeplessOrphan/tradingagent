"""Challenger: L1 sparse logistic regression, stronger regularisation (C=0.03)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    name = "l1_logreg_strong"
    version = "v1"
    retrain_every = 21

    C = 0.03
    MIN_ROWS = 500
    CLIP = 6.0
    SEED = 7

    def __init__(self):
        self.clf = LogisticRegression(
            penalty="l1", solver="liblinear", C=self.C, max_iter=1000, random_state=self.SEED,
        )
        self.mean = np.zeros(len(FEATURES))
        self.std = np.ones(len(FEATURES))
        self.fitted = False
        self.const_p = 0.5

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=FEATURES)
        self.fitted = False
        if len(train) < self.MIN_ROWS:
            return self
        y = train["y"].astype(int).to_numpy()
        if np.unique(y).size < 2:
            self.const_p = float(y.mean()) if y.size else 0.5
            return self

        X = train[FEATURES].to_numpy(dtype=float)
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std = np.where(std < 1e-12, 1.0, std)
        self.mean, self.std = mean, std
        Z = np.clip((X - mean) / std, -self.CLIP, self.CLIP)

        self.clf.fit(Z, y)
        self.fitted = True
        return self

    def _standardize(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows[FEATURES].to_numpy(dtype=float)
        Z = (X - self.mean) / self.std
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(Z, -self.CLIP, self.CLIP)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), self.const_p)
        Z = self._standardize(rows)
        return self.clf.predict_proba(Z)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
