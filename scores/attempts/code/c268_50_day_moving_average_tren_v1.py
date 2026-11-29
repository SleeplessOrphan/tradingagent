"""Challenger: champion + SMA50 call gate (calls only when close > SMA50), spec version."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "sma50_call_gate"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20      # realized vol window (trading days)
    PCT_WINDOW = 100     # rolling window for the volatility percentile
    PCT_Q = 0.75         # stand aside when vol is above its 75th percentile
    MIN_HIST = 50        # minimum history needed before the vol filter can fire
    SMA_WINDOW = 50      # trend filter window
    SMA_TOL = 0.0        # calls need close > SMA50 * (1 - SMA_TOL)
    SLOPE_LAG = 0        # 0 = no slope requirement; otherwise SMA must be rising over this many days
    UP_THR = 0.58        # bullish threshold (matches strategy default up_threshold)

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.sma_hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        self._build_hist(data)
        return self

    def _build_hist(self, data: pd.DataFrame) -> None:
        # Rolling statistics are causal: the value at date d uses only data up to d.
        self.vol_hist = {}
        self.sma_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            dts = pd.to_datetime(g["date"]).values
            vol = (
                g["ret_1"].astype(float)
                .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
                .std()
            )
            sma = (
                g["close"].astype(float)
                .rolling(self.SMA_WINDOW, min_periods=self.SMA_WINDOW)
                .mean()
            )
            self.vol_hist[sym] = (dts, vol.values)
            self.sma_hist[sym] = (dts, sma.values)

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

    def _call_ok(self, sym, date, close) -> bool:
        # Trend gate for bullish trades: close must be above SMA50 (using data up to the row's date).
        hist = self.sma_hist.get(sym)
        if hist is None:
            return False
        d, s = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < 0:
            return False
        sma = s[idx]
        if np.isnan(sma) or np.isnan(close):
            return False
        if close <= sma * (1.0 - self.SMA_TOL):
            return False
        if self.SLOPE_LAG > 0:
            j = idx - self.SLOPE_LAG
            if j < 0 or np.isnan(s[j]) or sma <= s[j]:
                return False
        return True

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        closes = rows["close"].values.astype(float)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
                continue
            if p[i] >= self.UP_THR and not self._call_ok(syms[i], dates[i], closes[i]):
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
