"""Challenger: champion v11 forecasts (LightGBM + trailing-vol stand-aside + crash-search call skip + no SPY)
traded as Deflow-style credit spreads instead of OTM single calls.

Variant A (weakest filter): no volatility-regime check. Every valid champion signal is traded as a credit
spread. The short leg is 3% OTM (roughly 0.22 delta), the spread is 4% wide and targets about 32 DTE (21-45).
Exits: take profit at 60% of max profit, stop at 50% of max loss, otherwise hold up to 20 days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {
        'structure': 'credit', 'strike_offset_pct': 0.03, 'spread_width_pct': 0.04,
        'target_dte': 32, 'min_dte': 21, 'max_dte': 45, 'hold_days': 20,
        'profit_take_pct': 0.60, 'stop_loss_pct': 0.50, 'risk_per_trade_pct': 0.023,
        'max_open_positions': 6,
    }
    name = "deflow_credit_nofilter"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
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
        return bool(cur > thr)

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
