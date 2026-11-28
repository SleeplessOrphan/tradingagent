"""Challenger v1: LightGBM forecast with an SMA200 trend-alignment filter.

Stand aside (p_up -> 0.5) when the raw signal would trade against the 200-day trend.
Trend gap uses only closes strictly before the row's close for the SMA, and the
relative price index is rebuilt from causal ret_1 history.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "sma200_stand_aside"
    version = "v1"
    retrain_every = 21

    SMA_WINDOW = 200
    BAND = 0.0      # stand aside only when close is on the opposing side of SMA by more than this
    KEEP = 0.0      # 0.0 -> set p_up to 0.5 ; 0.5 -> shrink halfway toward 0.5
    LONG_T = 0.58
    SHORT_T = 0.42
    SEED = 7

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._hist = None
        self._gap = {}

    def _trend_map(self, hist):
        d = hist.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
        r = pd.to_numeric(d["ret_1"], errors="coerce").fillna(0.0).clip(lower=-0.99)
        d["price"] = np.exp(np.log1p(r).groupby(d["symbol"]).cumsum())
        sma = d.groupby("symbol")["price"].transform(
            lambda s: s.rolling(self.SMA_WINDOW, min_periods=self.SMA_WINDOW).mean().shift(1)
        )
        d["gap"] = d["price"] / sma - 1.0
        return {(dt, sy): g for dt, sy, g in zip(d["date"], d["symbol"], d["gap"])}

    def _gaps_for(self, rows):
        keys = list(zip(rows["date"], rows["symbol"]))
        if self._hist is not None and any(k not in self._gap for k in keys):
            self._gap = self._trend_map(self._hist)
        return np.array([self._gap.get(k, np.nan) for k in keys], dtype=float)

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self._hist = data[["date", "symbol", "ret_1"]].copy()
        self._gap = self._trend_map(self._hist)
        self.fitted = True
        return self

    def predict_proba(self, rows):
        raw = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        gaps = self._gaps_for(rows)
        p = raw.copy()
        valid = np.isfinite(gaps)
        against = valid & (
            ((p >= self.LONG_T) & (gaps < -self.BAND)) |
            ((p <= self.SHORT_T) & (gaps > self.BAND))
        )
        p[against] = 0.5 + self.KEEP * (p[against] - 0.5)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
