"""Challenger: LightGBM + trend-aligned filter, variant A (soft shrink, weakest filter).

Counter-trend signals (P(up) >= 0.58 with Close below SMA50, or P(up) <= 0.42 with Close
above SMA50) are shrunk halfway toward 0.5 instead of being neutralised. The trend
sign comes from the row's own gap_sma50 feature, which only uses prices up to that
row's close. Rows without a 50-day history are set to 0.5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "lgbm_trend_soft"
    version = "v1"
    retrain_every = 21

    # filter settings
    trend_margin = 0.0      # gap_sma50 must be beyond +/- this to count as counter-trend
    shrink = 0.5            # counter-trend edge kept (1.0 = no filter, 0.0 = neutralise)

    def __init__(self):
        from lightgbm import LGBMClassifier

        # same deliberately small, heavily regularised model as the champion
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

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        gap = rows["gap_sma50"].to_numpy(dtype=float)

        # no 50-day history -> neutral
        no_hist = ~np.isfinite(gap)
        gap_f = np.where(no_hist, 0.0, gap)

        # counter-trend: bullish signal below SMA50, bearish signal above SMA50
        counter_up = (p >= 0.58) & (gap_f < -self.trend_margin)
        counter_dn = (p <= 0.42) & (gap_f > self.trend_margin)
        counter = counter_up | counter_dn

        p_adj = np.where(counter, 0.5 + (p - 0.5) * self.shrink, p)
        p_adj = np.where(no_hist, 0.5, p_adj)
        return np.clip(p_adj, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
