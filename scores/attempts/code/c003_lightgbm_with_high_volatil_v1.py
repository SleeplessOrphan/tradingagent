"""Challenger: LightGBM + high-volatility regime filter, weak variant.

Sets p_up = 0.5 (stand aside) when the asset's 20-day realized volatility sits in
the top 10% of its own trailing 252-day history. Only the top decile is filtered.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "lgbm_volfilter_weak"
    version = "v1"
    retrain_every = 21

    VOL_Q = 0.90          # filter only the top decile of volatility
    VOL_WINDOW = 252      # trailing window for the volatility distribution
    MIN_HIST = 60         # minimum history before the filter can apply
    MIN_CHILD = 200       # reference min_child_samples (heavily regularised)
    SEED = 7

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=self.MIN_CHILD, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=5.0, random_state=self.SEED,
            n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._vol_hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))

        # Per-symbol volatility history. Only ever read with date strictly before
        # the row being predicted, so no future information is used.
        h = data[["date", "symbol", "vol_20"]].dropna()
        self._vol_hist = {}
        for sym, g in h.groupby("symbol"):
            g = g.sort_values("date")
            self._vol_hist[sym] = (
                pd.to_datetime(g["date"]).values,
                g["vol_20"].to_numpy(dtype=float),
            )
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].to_numpy()
        vols = rows["vol_20"].to_numpy(dtype=float)
        for i in range(len(p)):
            cur = vols[i]
            if not np.isfinite(cur):
                continue
            hist = self._vol_hist.get(syms[i])
            if hist is None:
                continue
            hd, hv = hist
            k = np.searchsorted(hd, dates[i], side="left")  # history strictly before this date
            past = hv[max(0, k - (self.VOL_WINDOW - 1)):k]
            if len(past) + 1 < self.MIN_HIST:
                continue
            pct = (np.sum(past <= cur) + 1) / (len(past) + 1)
            if pct >= self.VOL_Q:
                p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
