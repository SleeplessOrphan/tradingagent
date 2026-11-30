"""Variant C (weaker filtering): 5d RV < 0.85 x 20d RV override, calls only (rebounds), and only when
vol is not in the extreme top decile of its own 100-day history."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "volcontract_override_c"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    SHORT_WINDOW = 5
    CONTRACT_RATIO = 0.85
    PCT_WINDOW = 100
    PCT_Q = 0.75
    EXTREME_Q = 0.95
    MIN_HIST = 50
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
            r = g["ret_1"].astype(float)
            vol = r.rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std()
            vs = r.rolling(self.SHORT_WINDOW, min_periods=self.SHORT_WINDOW).std()
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values, vs.values)

    def _state(self, sym, date) -> int:
        """0 = trade normally, 1 = stand aside, 2 = stand aside unless a bullish call (override for calls only)."""
        hist = self.vol_hist.get(sym)
        if hist is None:
            return 0
        d, v, vs = hist
        idx = int(np.searchsorted(d, date, side="left"))
        if idx < self.MIN_HIST:
            return 0
        cur = v[idx - 1]
        window = v[max(0, idx - self.PCT_WINDOW):idx]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < self.MIN_HIST:
            return 0
        thr = float(np.quantile(window, self.PCT_Q))
        if not cur > thr:
            return 0
        ext = float(np.quantile(window, self.EXTREME_Q))
        s = vs[idx - 1]
        if cur <= ext and not np.isnan(s) and s < self.CONTRACT_RATIO * cur:
            return 2
        return 1

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == "SPY":
                p[i] = 0.5
                continue
            st = self._state(syms[i], dates[i])
            if st == 1 or (st == 2 and p[i] < 0.5):
                p[i] = 0.5
            elif p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
