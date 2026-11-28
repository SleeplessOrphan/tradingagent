"""Challenger v1: LightGBM base forecast with strong continuous power shrinkage (exponent 1.60)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "power_shrink_strong"
    version = "v1"
    retrain_every = 21

    SHRINK_EXP = 1.60
    CLIP_LO = 0.01
    CLIP_HI = 0.99
    SEED = 7

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=1, verbose=-1,
        )
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def _shrink(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        delta = p - 0.5
        out = 0.5 + np.sign(delta) * 0.5 * np.power(2.0 * np.abs(delta), self.SHRINK_EXP)
        return np.clip(out, self.CLIP_LO, self.CLIP_HI)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        raw = self.clf.predict_proba(rows[FEATURES])[:, 1]
        return self._shrink(raw)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
