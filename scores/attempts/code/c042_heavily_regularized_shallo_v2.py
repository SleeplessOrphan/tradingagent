"""Challenger v2: shallow, regularised LightGBM (medium setting, slightly more capacity)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


def _make_clf() -> LGBMClassifier:
    return LGBMClassifier(
        max_depth=3, num_leaves=8, n_estimators=100, learning_rate=0.03,
        min_child_samples=100, colsample_bytree=0.6, subsample=0.8, subsample_freq=1,
        reg_alpha=1.0, reg_lambda=5.0, random_state=42, n_jobs=1, verbose=-1,
    )


class Challenger:
    name = "shallow_lgbm_mid"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = _make_clf()
        self.fitted = False
        self.prior = 0.5

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        self.fitted = False
        self.prior = float(train["y"].mean()) if len(train) > 0 else 0.5
        if train["y"].nunique() < 2 or len(train) < 500:
            return self
        self.clf = _make_clf()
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
