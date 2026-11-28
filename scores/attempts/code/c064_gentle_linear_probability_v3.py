"""Variant C (strong): champion LightGBM + linear probability shrinkage (0.75) + trailing vol-percentile mask (>0.70)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "shrink_volmask_strong"
    version = "v1"
    retrain_every = 21

    SHRINK = 0.75        # p_shrunk = 0.5 + SHRINK * (p - 0.5)
    VOL_THRESH = 0.70    # mask to 0.5 when trailing vol percentile above this
    VOL_WINDOW = 252     # trading days used for the percentile
    MIN_HIST = 60        # minimum history before the mask can apply

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._hist = {}

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True

        # volatility history for the percentile mask; always filtered by row date at predict time
        hist = data[["date", "symbol", "vol_20"]]
        self._hist = {}
        for sym, g in hist.groupby("symbol", sort=False):
            g = g.sort_values("date")
            dates = pd.to_datetime(g["date"]).to_numpy()
            vols = g["vol_20"].to_numpy(dtype=float)
            self._hist[sym] = (dates, vols)
        return self

    def _vol_pct(self, sym, date, v):
        h = self._hist.get(sym)
        if h is None or not np.isfinite(v):
            return np.nan
        dates, vols = h
        n = np.searchsorted(dates, pd.Timestamp(date).to_datetime64(), side="right")
        window = vols[max(0, n - self.VOL_WINDOW):n]
        window = window[np.isfinite(window)]
        if len(window) < self.MIN_HIST:
            return np.nan
        return float(np.mean(window <= v))

    def predict_proba(self, rows):
        raw = self.clf.predict_proba(rows[FEATURES])[:, 1]
        p = 0.5 + self.SHRINK * (raw - 0.5)
        syms = rows["symbol"].tolist()
        dates = pd.to_datetime(rows["date"]).tolist()
        vols = rows["vol_20"].to_numpy(dtype=float)
        out = p.copy()
        for i in range(len(out)):
            pct = self._vol_pct(syms[i], dates[i], vols[i])
            if np.isfinite(pct) and pct > self.VOL_THRESH:
                out[i] = 0.5
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
