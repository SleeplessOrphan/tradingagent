"""Challenger: LightGBM direction model with a realized-volatility percentile entry filter.

Entries are blocked when the 20-day realized vol (vol_20) sits above the 0.90 percentile
of its own trailing 252-day history. Blocking is done by returning p_up = 0.5, which
falls inside the neutral band of the strategy thresholds, so no spread is opened.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "c041_volrank_cut90"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.035,
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 40,
        "hold_days": 8,
        "profit_take_pct": 0.60,
        "stop_loss_pct": 0.50,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": False,
        "max_open_positions": 6,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }
    vol_cutoff = 0.90
    lookback = 252
    min_hist = 120

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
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

        # Volatility history per symbol. It is only ever read at predict time with
        # date <= the predicted row's date, so it stays causal.
        h = data[["date", "symbol", "vol_20"]].dropna(subset=["vol_20"])
        hd = pd.DataFrame({
            "d": pd.to_datetime(h["date"]).values.astype("datetime64[ns]").astype("int64"),
            "s": h["symbol"].values,
            "v": h["vol_20"].values.astype(float),
        }).sort_values(["s", "d"])
        hist = {}
        for sym, g in hd.groupby("s", sort=False):
            hist[sym] = (g["d"].values, g["v"].values)
        self._hist = hist
        return self

    def predict_proba(self, rows):
        p = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float).copy()
        dd = pd.to_datetime(rows["date"]).values.astype("datetime64[ns]").astype("int64")
        syms = rows["symbol"].values
        vols = rows["vol_20"].values.astype(float)
        for i in range(len(p)):
            allow = False
            h = self._hist.get(syms[i])
            if h is not None and not np.isnan(vols[i]):
                hd, hv = h
                j = int(np.searchsorted(hd, dd[i], side="right"))
                win = hv[max(0, j - self.lookback):j]
                if len(win) >= self.min_hist:
                    pct = float(np.mean(win <= vols[i]))
                    allow = pct <= self.vol_cutoff
            if not allow:
                p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
