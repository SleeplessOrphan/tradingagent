"""Challenger: shallow, heavily regularised LightGBM (stronger setting, per planner spec)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "shallow_lgbm_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=100, learning_rate=0.03, num_leaves=3, max_depth=2,
            min_child_samples=300, reg_alpha=2.0, reg_lambda=20.0,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
            random_state=7, n_jobs=4, verbose=-1,
            deterministic=True, force_row_wise=True,
        )
        self.fitted = False
        self.prior = 0.5

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) < 500 or train["y"].nunique() < 2:
            self.fitted = False
            self.prior = float(train["y"].mean()) if len(train) else 0.5
            return self
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        if not self.fitted:
            return np.full(n, self.prior, dtype=float)
        p = self.clf.predict_proba(rows[FEATURES])[:, 1]
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
