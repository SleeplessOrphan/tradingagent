"""Challenger v1: LightGBM with a weak trend filter.

A counter-trend signal is vetoed (p_up set to 0.5) only when close is clearly on the
other side of the 50-day SMA: gap_sma50 must exceed a 1% margin against the trade.
gap_sma50 is the row's own causal close-vs-SMA50 gap (close / SMA50 - 1), so it uses
only prices up to that row's close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "trend_filter_weak"
    version = "v1"
    retrain_every = 21

    BULL_T = 0.58
    BEAR_T = 0.42
    NEUTRAL = 0.5
    TREND_MARGIN = 0.01

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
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

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float).copy()
        gap = rows["gap_sma50"].to_numpy(dtype=float)
        against_bull = (p >= self.BULL_T) & (gap < -self.TREND_MARGIN)
        against_bear = (p <= self.BEAR_T) & (gap > self.TREND_MARGIN)
        p[against_bull | against_bear] = self.NEUTRAL
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
