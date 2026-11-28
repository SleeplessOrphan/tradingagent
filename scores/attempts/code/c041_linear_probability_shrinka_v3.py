"""Challenger: LightGBM probabilities with linear shrinkage toward 0.5 (k = 0.60, stronger filtering)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

SHRINK = 0.60
SEED = 7


class Challenger:
    name = "lgbm_shrink_060"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = LGBMClassifier(
            max_depth=3, n_estimators=60, learning_rate=0.04, min_child_samples=45,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.0,
            subsample=0.8, subsample_freq=1,
            random_state=SEED, n_jobs=4, verbose=-1, deterministic=True,
        )
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) < 500 or train["y"].nunique() < 2:
            self.fitted = False
            return self
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), 0.5)
        p = self.clf.predict_proba(rows[FEATURES])[:, 1]
        p_cal = 0.5 + SHRINK * (p - 0.5)
        return np.clip(p_cal, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
