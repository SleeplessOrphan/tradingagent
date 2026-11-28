"""Champion LightGBM forecast with a universe breadth regime filter (medium setting).

Breadth is the fraction of universe symbols on the same date that sit above their
short-term moving average. The features available here do not include a 20-day SMA gap,
so gap_sma10 > 0 is used as the closest available proxy. Breadth only uses rows from the
prediction date, so no future information leaks in.

Medium filter: calls are neutralised when breadth < 0.40, puts when breadth > 0.60.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "breadth_filter_medium"
    version = "v1"
    retrain_every = 21

    BREADTH_LO = 0.40
    BREADTH_HI = 0.60
    CALL_T = 0.58
    PUT_T = 0.42

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=4, verbose=-1,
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

    def _breadth(self, rows: pd.DataFrame) -> np.ndarray:
        above = (rows["gap_sma10"].to_numpy(dtype=float) > 0).astype(float)
        dates = rows["date"].to_numpy()
        return pd.Series(above).groupby(dates).transform("mean").to_numpy()

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float).copy()
        breadth = self._breadth(rows)
        bearish = breadth < self.BREADTH_LO
        bullish = breadth > self.BREADTH_HI
        p = np.where((p >= self.CALL_T) & bearish, 0.5, p)
        p = np.where((p <= self.PUT_T) & bullish, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
