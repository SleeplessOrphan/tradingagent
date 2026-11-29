"""Challenger: ATR-normalised strike idea as a symbol filter (weak). The strategy dict is static, so the
per-symbol ATR strike can't be set per trade. Instead, symbols whose 14-day ATR% is too high for a fixed
2% OTM strike are skipped (weak: only the extreme-volatility tail)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "atr_strike_weak"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    ATR_WINDOW = 14
    ATR_MAX = 0.035      # skip symbols whose ATR% is above this (fixed 2% strike too close)
    ATR_MIN = 0.0        # no low-volatility exclusion in this variant
    ATR_NAN_OK = True    # keep symbols with no ATR history

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.atr_hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        self._build_vol(data)
        self._build_atr(data)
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

    def _build_atr(self, data: pd.DataFrame) -> None:
        # Causal 14-day ATR as a fraction of close (rolling over past bars only).
        self.atr_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            high = g["high"].astype(float)
            low = g["low"].astype(float)
            close = g["close"].astype(float)
            prev = close.shift(1)
            tr = pd.concat(
                [high - low, (high - prev).abs(), (low - prev).abs()], axis=1
            ).max(axis=1)
            atr = tr.rolling(self.ATR_WINDOW, min_periods=self.ATR_WINDOW).mean()
            pct = atr / close
            self.atr_hist[sym] = (pd.to_datetime(g["date"]).values, pct.values)

    def _atr_pct(self, sym, date) -> float:
        hist = self.atr_hist.get(sym)
        if hist is None:
            return np.nan
        d, v = hist
        idx = int(np.searchsorted(d, date, side="right"))  # includes the row's own close
        if idx < 1:
            return np.nan
        return float(v[idx - 1])

    def _atr_ok(self, sym, date) -> bool:
        a = self._atr_pct(sym, date)
        if np.isnan(a):
            return self.ATR_NAN_OK
        return self.ATR_MIN <= a <= self.ATR_MAX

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
        return bool(cur > thr)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]) or not self._atr_ok(syms[i], dates[i]):
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
