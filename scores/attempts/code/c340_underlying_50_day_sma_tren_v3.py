"""Challenger: champion (LightGBM + trailing-vol stand-aside, OTM single calls) with an SMA50 trend gate on call entries.
Variant C (stronger): a bullish call is only taken when the underlying closes above a rising 50-day SMA
(SMA50 higher than it was 10 trading days earlier)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "sma50_slope_gate"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20      # realized vol window (trading days)
    PCT_WINDOW = 100     # rolling window for the volatility percentile
    PCT_Q = 0.75         # stand aside when vol is above its 75th percentile (medium filter)
    MIN_HIST = 50        # minimum history needed before the filter can fire
    UP_T = 0.58          # bullish threshold (champion default)
    SMA_N = 50           # trend filter moving-average length
    BUFFER = 0.0         # call allowed only if close > SMA50
    SLOPE_LAG = 10       # and SMA50 must be rising over the last 10 trading days (stronger filter)

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.trend_hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        self._build_vol(data)
        self._build_trend(data)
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

    def _build_trend(self, data: pd.DataFrame) -> None:
        # SMA50 at date d uses closes up to and including d (causal rolling mean).
        self.trend_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            close = g["close"].astype(float)
            sma = close.rolling(self.SMA_N, min_periods=self.SMA_N).mean()
            self.trend_hist[sym] = (
                pd.to_datetime(g["date"]).values,
                close.values,
                sma.values,
            )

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

    def _trend_ok(self, sym, date) -> bool:
        # Bullish call allowed only in a confirmed uptrend: close above a rising SMA50.
        hist = self.trend_hist.get(sym)
        if hist is None:
            return False
        d, c, s = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1  # last observation on or before the row date
        if idx < 0 or idx < self.SLOPE_LAG:
            return False
        cur_s = s[idx]
        cur_c = c[idx]
        if np.isnan(cur_s) or np.isnan(cur_c):
            return False
        if cur_c <= cur_s * (1.0 - self.BUFFER):
            return False
        if self.SLOPE_LAG > 0:
            prev = s[idx - self.SLOPE_LAG]
            if np.isnan(prev) or cur_s <= prev:
                return False
        return True

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif p[i] >= self.UP_T and not self._trend_ok(syms[i], dates[i]):
                # trend gate: block the bullish call entry (neutral forecast, no trade)
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
