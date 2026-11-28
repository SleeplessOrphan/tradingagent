"""Shallow LightGBM with a confidence deadband (strong variant: wide band, heavier regularisation)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "deadband_strong"
    version = "v1"
    retrain_every = 21

    BAND = 0.08
    CLIP_LO = 0.20
    CLIP_HI = 0.80

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.03, num_leaves=4, max_depth=2,
            min_child_samples=120, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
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

    def _calibrate(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        out = np.where(np.abs(p - 0.5) < self.BAND, 0.5, p)
        return np.clip(out, self.CLIP_LO, self.CLIP_HI)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        raw = self.clf.predict_proba(rows[FEATURES])[:, 1]
        return self._calibrate(raw)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
