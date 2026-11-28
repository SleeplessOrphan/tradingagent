"""Challenger: LightGBM forecast with a trailing-volatility-percentile trade filter.

Stands aside (p_up = 0.5) when the symbol's trailing 60-day volatility percentile
falls outside the band. Variant: medium filter (the planner's 0.20 / 0.70 band).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "volband_mid"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 60      # trailing realised-vol window (days)
    PCT_WINDOW = 252     # history used for the volatility percentile
    PCT_MIN = 120        # minimum valid history before the percentile is defined
    BAND_LO = 0.20       # stand aside below this percentile
    BAND_HI = 0.70       # stand aside above this percentile

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._pct = {}
        self._pct_upto = None
        self._hist = None

    # ---- volatility percentile helpers (all causal: value at t uses data up to t) ----
    def _rank_pct(self, v):
        n = len(v)
        win = self.PCT_WINDOW
        vp = np.concatenate([np.full(win - 1, np.nan), v])
        W = sliding_window_view(vp, win)          # shape (n, win); row i ends at v[i]
        valid = ~np.isnan(W)
        cnt = valid.sum(axis=1)
        le = ((W <= v[:, None]) & valid).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            pct = le / cnt
        pct = np.asarray(pct, dtype=float)
        pct[(cnt < self.PCT_MIN) | np.isnan(v)] = np.nan
        return pct

    def _pct_table(self, hist):
        out = {}
        for s, g in hist.groupby("symbol", sort=False):
            r = pd.Series(g["ret_1"].to_numpy(dtype=float))
            v = r.rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std(ddof=0).to_numpy()
            pct = self._rank_pct(v)
            dates = pd.to_datetime(g["date"]).to_numpy()
            for d, p in zip(dates, pct):
                if not np.isnan(p):
                    out[(pd.Timestamp(d), s)] = float(p)
        return out

    def _lookup(self, rows):
        dates = pd.to_datetime(rows["date"]).to_numpy()
        syms = rows["symbol"].to_numpy()
        keys = [(pd.Timestamp(d), s) for d, s in zip(dates, syms)]
        missing = [k for k in keys if k not in self._pct]
        if missing and self._hist is not None and len(keys) > 0:
            dmax = max(k[0] for k in keys)
            if self._pct_upto is None or dmax > self._pct_upto:
                h = self._hist[pd.to_datetime(self._hist["date"]) <= dmax]
                self._pct.update(self._pct_table(h))
                self._pct_upto = dmax
        return np.array([self._pct.get(k, np.nan) for k in keys], dtype=float)

    # ---- interface ----
    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        hist = data[["date", "symbol", "ret_1"]].sort_values(["symbol", "date"])
        self._hist = hist
        self._pct = self._pct_table(hist)
        self._pct_upto = pd.Timestamp(pd.to_datetime(data["date"]).max())
        return self

    def predict_proba(self, rows):
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        pct = self._lookup(rows)
        stand_aside = np.isnan(pct) | (pct < self.BAND_LO) | (pct > self.BAND_HI)
        p = np.where(stand_aside, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
