"""Challenger: champion (LightGBM + trailing-vol stand-aside, OTM single calls, 40 DTE, vol q=0.70) with a strict trend filter: bullish calls only when close is above SMA50 and SMA10 is above SMA50."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 16, 'stop_loss_pct': 0.5, 'target_dte': 40, 'min_dte': 28, 'max_dte': 55, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "trend50_strict"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20      # realized vol window (trading days)
    PCT_WINDOW = 100     # rolling window for the volatility percentile
    PCT_Q = 0.70         # stand aside when vol is above its 70th percentile
    MIN_HIST = 50        # minimum history needed before the filter can fire
    GAP_MIN = 0.0        # strict trend filter: close > SMA50 ...
    REQUIRE_ALIGN = True # ... and SMA10 > SMA50 (aligned uptrend)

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
        # Realized vol at date d uses only ret_1 up to d (causal rolling std).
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
        # only use vol observations strictly before the row's date (i.e. up to t-1)
        idx = int(np.searchsorted(d, date, side="left"))
        if idx < self.MIN_HIST:
            return False
        cur = v[idx - 1]
        window = v[max(0, idx - self.PCT_WINDOW):idx]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < self.MIN_HIST:
            return False
        thr = float(np.quantile(window, self.PCT_Q))
        return bool(cur > thr)

    def _trend_ok(self, rows: pd.DataFrame) -> np.ndarray:
        # gap_sma50 is close / SMA50 - 1 and sma10_vs_50 is SMA10 / SMA50 - 1,
        # both computed from data up to the row's close (causal).
        gap = rows["gap_sma50"].astype(float).values
        ok = gap > self.GAP_MIN  # NaN compares False -> blocked
        if self.REQUIRE_ALIGN:
            align = rows["sma10_vs_50"].astype(float).values
            ok = ok & (align > 0)
        return ok

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
        # trend filter: block bullish (call) signals when the trend condition fails
        trend_ok = self._trend_ok(rows)
        bull_blocked = (p > 0.5) & (~trend_ok)
        p[bull_blocked] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
