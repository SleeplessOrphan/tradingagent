"""Challenger (strong trend filter): LightGBM with lagged sma50 AND sma10 trend alignment required."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

SEED = 7
LONG_T = 0.58
SHORT_T = 0.42
NEUTRAL_P = 0.50
TREND_BAND = 0.0       # any lagged deviation from the average counts as the trend
USE_SMA10 = True       # strong: trades must also agree with lagged sma10 direction
MAX_LAG_DAYS = 7       # previous observation must be within 7 calendar days


class Challenger:
    name = "trend_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=SEED, n_jobs=-1, verbose=-1,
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
        self._build_history(data)
        return self

    def _build_history(self, data):
        h = data[["date", "symbol", "gap_sma50", "gap_sma10"]]
        self._hist = {}
        for sym, g in h.groupby("symbol", sort=False):
            g = g.sort_values("date")
            ds = pd.to_datetime(g["date"]).values.astype("datetime64[ns]")
            a50 = g["gap_sma50"].to_numpy(dtype=float)
            a10 = g["gap_sma10"].to_numpy(dtype=float)
            self._hist[sym] = (ds, a50, a10)

    def _lagged(self, rows):
        n = len(rows)
        g50 = np.full(n, np.nan)
        g10 = np.full(n, np.nan)
        dates = pd.to_datetime(rows["date"]).values.astype("datetime64[ns]")
        syms = rows["symbol"].to_numpy()
        lag_max = np.timedelta64(MAX_LAG_DAYS, "D")
        for i in range(n):
            rec = self._hist.get(syms[i])
            if rec is None:
                continue
            ds, a50, a10 = rec
            j = int(np.searchsorted(ds, dates[i], side="left")) - 1
            if j < 0:
                continue
            if dates[i] - ds[j] > lag_max:
                continue
            g50[i] = a50[j]
            g10[i] = a10[j]
        return g50, g10

    def predict_proba(self, rows):
        raw = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        g50, g10 = self._lagged(rows)
        long_sig = raw >= LONG_T
        short_sig = raw <= SHORT_T
        down = g50 < -TREND_BAND
        up = g50 > TREND_BAND
        bad_long = long_sig & down
        bad_short = short_sig & up
        if USE_SMA10:
            bad_long = bad_long | (long_sig & (g10 < -TREND_BAND))
            bad_short = bad_short | (short_sig & (g10 > TREND_BAND))
        p = raw.copy()
        p[bad_long | bad_short] = NEUTRAL_P
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(x)) for s, d, x in zip(rows["symbol"], rows["date"], p)]
