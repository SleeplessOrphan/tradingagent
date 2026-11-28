"""Challenger v1c (stronger regularisation): depth-3 LightGBM with large leaves and stiffer L2."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "constrained_depth_lgbm_strong"
    version = "v1c"
    retrain_every = 21

    def __init__(self):
        from lightgbm import LGBMClassifier

        # Stronger constraint: depth 3, 8 leaves, 80-sample minimum leaves, stiffer L2,
        # fewer columns per tree. The trailing-volatility stand-aside filter lives in the
        # agent layer, not in the model.
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=8, max_depth=3,
            min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_lambda=10.0, random_state=7, n_jobs=4, verbose=-1,
        )
        self.base_rate = 0.5
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) < 500 or train["y"].nunique() < 2:
            self.base_rate = float(train["y"].mean()) if len(train) else 0.5
            self.fitted = False
            return self
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.base_rate = float(train["y"].mean())
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), self.base_rate, dtype=float)
        p = self.clf.predict_proba(rows[FEATURES])[:, 1]
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
