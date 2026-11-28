"""HistGradientBoosting challenger, heavy regularisation (stronger filtering)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "hgb_heavy"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=3,
            min_samples_leaf=200,
            l2_regularization=5.0,
            learning_rate=0.03,
            random_state=42,
        )
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = train[FEATURES].to_numpy(dtype=float)
        y = train["y"].astype(int).to_numpy()
        self.clf.fit(X, y)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows[FEATURES].to_numpy(dtype=float)
        if not self.fitted:
            return np.full(len(rows), 0.5)
        p = self.clf.predict_proba(X)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
