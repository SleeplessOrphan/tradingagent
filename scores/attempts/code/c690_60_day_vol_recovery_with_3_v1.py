"""Challenger: champion v11 (LightGBM + trailing-vol stand-aside + crash-search call skip, OTM single calls)
with a 60-day post-peak volatility recovery relaxation and 38-DTE / 2.4% risk / 6 positions.

Recovery relaxation (medium): when the trailing-vol filter would stand aside, it is lifted if the peak
of realised vol over the previous 60 trading days was a real spike (>= 1.3x the 100-day median) and the
current vol has fallen to <= 75% of that peak, i.e. the market is recovering after a crash."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 38, 'min_dte': 28, 'max_dte': 52, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.024, 'max_open_positions': 6}
    name = "vol_recov60_dte38_risk24_med"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    PEAK_WINDOW = 60      # look back 60 trading days for the vol peak
    RECOVER_FRAC = 0.75   # relax once vol is <= 75% of that peak
    SPIKE_MULT = 1.3      # peak must be at least 1.3x the 100-day median vol
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        self._build_vol(data)
        return self

    def _build_vol(self, data: pd.DataFrame) -> None:
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = (
                g["ret_1"].astype(float)
                .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
                .std()
            )
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values)

    def _stand_aside(self, sym, date) -> bool:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v = hist
        idx = int(np.searchsorted(d, date, side="left"))
        if idx < self.MIN_HIST:
            return False
        cur = v[idx - 1]
        window = v[max(0, idx - self.PCT_WINDOW):idx]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < self.MIN_HIST:
            return False
        thr = float(np.quantile(window, self.PCT_Q))
        if not cur > thr:
            return False
        # post-peak recovery relaxation
        recent = v[max(0, idx - self.PEAK_WINDOW):idx]
        recent = recent[~np.isnan(recent)]
        if len(recent) > 0:
            peak = float(np.max(recent))
            med = float(np.median(window))
            if med > 0 and peak >= self.SPIKE_MULT * med and cur <= self.RECOVER_FRAC * peak:
                return False
        return True

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
