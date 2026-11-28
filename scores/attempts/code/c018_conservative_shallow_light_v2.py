"""Shallow LightGBM with heavy L2 penalty: medium regularisation variant (planner spec)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "reg_lgbm_mid"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            max_depth=2, num_leaves=4, min_child_samples=150, learning_rate=0.03,
            n_estimators=100, reg_lambda=25.0, colsample_bytree=0.7, subsample=0.8,
            subsample_freq=1, random_state=42, n_jobs=1, verbose=-1,
        )
        self.const = None
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        y = train["y"].astype(int)
        if len(train) < 500 or y.nunique() < 2:
            self.const = float(y.mean()) if len(y) else 0.5
            self.fitted = False
            return self
        self.clf.fit(train[FEATURES], y)
        self.const = None
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        if not self.fitted:
            v = self.const if self.const is not None else 0.5
            return np.full(n, v, dtype=float)
        return self.clf.predict_proba(rows[FEATURES])[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
