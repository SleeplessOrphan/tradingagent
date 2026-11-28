from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    name = "deep_otm_credit_buffer_medium"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.56,
        "down_threshold": 0.44,
        "direction": "both",
        "structure": "credit",
        "strike_offset_pct": 0.04,
        "spread_width_pct": 0.025,
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 40,
        "hold_days": 10,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 1.0,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.10,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.mu = None
        self.sd = None
        self.clf = None
        self.const = 0.5

    def _matrix(self, df):
        return df[FEATURES].to_numpy(dtype=float)

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=FEATURES)
        y = train["y"].astype(int).to_numpy()
        X = self._matrix(train)

        if len(train) < 500 or len(np.unique(y)) < 2:
            self.clf = None
            self.const = float(np.mean(y)) if len(y) else 0.5
            self.mu = None
            self.sd = None
            return self

        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd = np.where(self.sd < 1e-12, 1.0, self.sd)
        Xs = (X - self.mu) / self.sd

        self.clf = LogisticRegression(C=0.5, max_iter=500, random_state=7)
        self.clf.fit(Xs, y)
        return self

    def predict_proba(self, rows):
        n = len(rows)
        if self.clf is None or self.mu is None:
            return np.full(n, self.const, dtype=float)
        X = self._matrix(rows)
        Xs = (X - self.mu) / self.sd
        Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)
        p = self.clf.predict_proba(Xs)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi))
                for s, d, pi in zip(rows["symbol"], rows["date"], p)]
