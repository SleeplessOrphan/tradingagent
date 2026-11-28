"""Challenger: champion (LightGBM + vol stand-aside, OTM single calls) plus a strict symmetric trend filter.
Bullish entries need close > 1% above SMA20; bearish puts need close below SMA20."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02}
    name = "trend_sma20_strict"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20      # realized vol window (trading days)
    PCT_WINDOW = 100     # rolling window for the volatility percentile
    PCT_Q = 0.75         # stand aside when vol is above its 75th percentile
    MIN_HIST = 50        # minimum history needed before the vol filter can fire
    SMA_WINDOW = 20      # trend filter moving average (trading days)
    UP = 0.58            # default up_threshold used to recognise bullish signals
    DOWN = 0.42          # default down_threshold used to recognise bearish signals
    BULL_MIN_GAP = 0.01  # bullish entry only if close is more than 1% above SMA20
    BEAR_MAX_GAP = 0.0   # bearish entry only if close is below SMA20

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
        self._build_vol(data)
        self._build_sma(data)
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

    def _build_sma(self, data: pd.DataFrame) -> None:
        # Causal rolling mean of close: value at date d uses closes up to and including d.
        self.sma_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            sma = (
                g["close"].astype(float)
                .rolling(self.SMA_WINDOW, min_periods=self.SMA_WINDOW)
                .mean()
            )
            self.sma_hist[sym] = (pd.to_datetime(g["date"]).values, sma.values)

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

    def _gap_to_sma(self, sym, date, close):
        # Returns close / SMA(close, SMA_WINDOW) - 1 at the row's own date, or None if unknown.
        hist = self.sma_hist.get(sym)
        if hist is None or not np.isfinite(close):
            return None
        d, s = hist
        idx = int(np.searchsorted(d, date, side="right"))
        if idx < 1 or d[idx - 1] != date:
            return None
        ref = s[idx - 1]
        if np.isnan(ref) or ref <= 0:
            return None
        return close / ref - 1.0

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        closes = rows["close"].values.astype(float)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
                continue
            gap = self._gap_to_sma(syms[i], dates[i], closes[i])
            if gap is None:
                continue
            if p[i] >= self.UP and gap <= self.BULL_MIN_GAP:
                p[i] = 0.5
            elif p[i] <= self.DOWN and self.BEAR_MAX_GAP is not None and gap >= self.BEAR_MAX_GAP:
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
