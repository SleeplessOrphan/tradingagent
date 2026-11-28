"""Deadband-shrunk LightGBM challenger (stronger filtering variant, delta=0.03).

Base model: the reference LightGBM classifier. P(up) is passed through a smooth
piecewise-linear deadband that pulls probabilities toward 0.5, so marginal
forecasts near 0.5 are damped and only more confident ones keep their edge.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


DEADBAND = 0.03


class Challenger:
    name = "deadband_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        # deliberately small and heavily regularised: daily returns are mostly noise
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
        )
        self.delta = DEADBAND
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def _shrink(self, p: np.ndarray) -> np.ndarray:
        d = self.delta
        dev = np.asarray(p, dtype=float) - 0.5
        mag = np.maximum(0.0, np.abs(dev) - d) / (1.0 - 2.0 * d)
        return np.clip(0.5 + np.sign(dev) * mag, 0.0, 1.0)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        raw = self.clf.predict_proba(rows[FEATURES])[:, 1]
        return self._shrink(raw)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
