"""Challenger: LightGBM forecast with a two-sided trailing volatility band (strong filter).

Stands aside (p_up = 0.5) when the 252-day trailing percentile of 20-day realised
volatility, lagged one day, is above 0.70 or below 0.25.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "vol_band_strong"
    version = "v1"
    retrain_every = 21

    WINDOW = 252
    MIN_OBS = 60
    LO = 0.25
    HI = 0.70
    SEED = 7

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._hist = {}

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))

        # trailing volatility history per symbol; predictions only read dates strictly before the row
        h = data[["date", "symbol", "vol_20"]].dropna(subset=["vol_20"])
        h = h.assign(date=pd.to_datetime(h["date"])).sort_values("date", kind="mergesort")
        self._hist = {}
        for sym, g in h.groupby("symbol", sort=False):
            self._hist[sym] = (g["date"].to_numpy(), g["vol_20"].to_numpy(dtype=float))
        self.fitted = True
        return self

    def _vol_pct(self, sym, d):
        h = self._hist.get(sym)
        if h is None:
            return None
        dates, vals = h
        i = int(np.searchsorted(dates, d, side="left"))  # vals[:i] are dates strictly before d
        if i < self.MIN_OBS + 1:
            return None
        cur = vals[i - 1]                       # one-day lag
        window = vals[max(0, i - self.WINDOW):i]  # trailing window ending at the lagged day
        return float(np.mean(window <= cur))

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        base = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float).copy()
        syms = rows["symbol"].to_numpy()
        dts = pd.to_datetime(rows["date"]).to_numpy()
        for k in range(len(base)):
            pct = self._vol_pct(syms[k], dts[k])
            if pct is not None and (pct > self.HI or pct < self.LO):
                base[k] = 0.5
        return np.clip(base, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
