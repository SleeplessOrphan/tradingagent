"""Variant C (stronger filter): trailing-volatility-percentile LightGBM, tighter exits and confidence sizing."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "hwm_target_c"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.62,
        "down_threshold": 0.38,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.05,
        "target_dte": 32,
        "min_dte": 24,
        "max_dte": 40,
        "hold_days": 10,
        "profit_take_pct": 0.60,
        "stop_loss_pct": 0.50,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 6,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=150, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=10.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.cols = list(FEATURES) + ["vol_pct"]
        self.ref = {}
        self.pooled = np.array([])
        self.const = None

    def _vol_pct(self, rows):
        vals = rows["vol_20"].values.astype(float)
        syms = rows["symbol"].values
        out = np.full(len(vals), np.nan)
        for i, (s, v) in enumerate(zip(syms, vals)):
            if np.isnan(v):
                continue
            ref = self.ref.get(s)
            if ref is None or len(ref) < 30:
                ref = self.pooled
            if len(ref) == 0:
                continue
            out[i] = np.searchsorted(ref, v, side="right") / len(ref)
        return out

    def _matrix(self, rows):
        X = rows[list(FEATURES)].astype(float).copy()
        X["vol_pct"] = self._vol_pct(rows)
        return X[self.cols]

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        self.ref = {}
        for s, grp in train.groupby("symbol")["vol_20"]:
            self.ref[s] = np.sort(grp.dropna().values.astype(float))
        self.pooled = np.sort(train["vol_20"].dropna().values.astype(float))
        if train["y"].nunique() < 2 or len(train) < 200:
            self.const = 0.5
            return self
        X = self._matrix(train)
        self.clf.fit(X, train["y"].astype(int).values)
        self.const = None
        return self

    def predict_proba(self, rows):
        if self.const is not None:
            return np.full(len(rows), self.const, dtype=float)
        X = self._matrix(rows)
        return np.clip(self.clf.predict_proba(X)[:, 1], 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
