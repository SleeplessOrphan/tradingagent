"""Challenger: LightGBM with a 1-day directional confirmation filter (strict variant).

A call signal (p >= 0.58) is kept only if yesterday's forecast for the same symbol
was at least 0.53 (a clear bullish lean). A put signal (p <= 0.42) is kept only if
yesterday's forecast was at most 0.47 (a clear bearish lean). Otherwise today's
forecast is reset to 0.50. Rows with no prior history for the symbol are unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "confirm_strict"
    version = "v1"
    retrain_every = 21

    ENTRY_HI = 0.58
    ENTRY_LO = 0.42
    CONFIRM_CALL = 0.53  # previous p_up must be >= this to confirm a call
    CONFIRM_PUT = 0.47   # previous p_up must be <= this to confirm a put
    NEUTRAL = 0.50

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
        )
        self.fitted = False
        self._hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True

        # keep per-symbol feature history for previous-day lookups (only used for dates
        # strictly before each predicted row, so no look-ahead)
        srt = data.sort_values(["symbol", "date"])
        self._hist = {}
        for sym, g in srt.groupby("symbol", sort=False):
            dts = pd.to_datetime(g["date"]).values
            X = g[FEATURES].to_numpy(dtype=float)
            self._hist[sym] = (dts, X)
        return self

    def _raw(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.clf.predict_proba(pd.DataFrame(X, columns=FEATURES))[:, 1], dtype=float
        )

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("model not fitted")
        n = len(rows)
        X_today = rows[FEATURES].to_numpy(dtype=float)
        p = self._raw(X_today)

        dts = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        prev_X = np.full((n, len(FEATURES)), np.nan)
        has_prev = np.zeros(n, dtype=bool)
        for i in range(n):
            h = self._hist.get(syms[i])
            if h is None:
                continue
            j = int(np.searchsorted(h[0], dts[i], side="left")) - 1
            if j >= 0:
                prev_X[i] = h[1][j]
                has_prev[i] = True

        out = p.copy()
        idx = np.where(has_prev)[0]
        if len(idx) > 0:
            p_prev = self._raw(prev_X[idx])
            p_now = p[idx]
            call_bad = (p_now >= self.ENTRY_HI) & (p_prev < self.CONFIRM_CALL)
            put_bad = (p_now <= self.ENTRY_LO) & (p_prev > self.CONFIRM_PUT)
            out[idx[call_bad | put_bad]] = self.NEUTRAL
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
