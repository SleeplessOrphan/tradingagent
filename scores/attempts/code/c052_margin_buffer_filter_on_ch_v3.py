"""Champion-style LightGBM with a 20-day volatility stand-aside and a strong probability deadband."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast

DEADBAND_LO = 0.36
DEADBAND_HI = 0.64
VOL_QUANTILE = 0.80


class Challenger:
    name = "deadband_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=4, verbose=-1,
        )
        self.vol_cut = None
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.vol_cut = float(train["vol_20"].quantile(VOL_QUANTILE))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        p = np.where((p >= DEADBAND_LO) & (p <= DEADBAND_HI), 0.5, p)
        if self.vol_cut is not None:
            vol = rows["vol_20"].to_numpy(dtype=float)
            p = np.where(vol > self.vol_cut, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
