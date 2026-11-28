"""Challenger: champion LightGBM with weak monotone trend constraints.

Only the strongest, most defensible priors are imposed: 20-day momentum is non-decreasing
in P(up) and 10-day overextension is non-increasing (short-term mean reversion). All other
features are unconstrained.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

_MONO_MAP = {
    "ret_1": 0,
    "ret_5": 0,
    "ret_20": 1,
    "gap_sma10": -1,
    "gap_sma50": 0,
    "sma10_vs_50": 0,
    "vol_20": 0,
    "vol_ratio": 0,
    "rsi_14": 0,
}
MONO_CONSTRAINTS = [_MONO_MAP[f] for f in FEATURES]


class Challenger:
    name = "mono_weak"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.seed = 7
        self.clf = None
        self.fitted = False

    def _make(self) -> LGBMClassifier:
        return LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.seed, n_jobs=-1, verbose=-1,
            monotone_constraints=MONO_CONSTRAINTS,
        )

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf = self._make()
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(rows[FEATURES])[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
