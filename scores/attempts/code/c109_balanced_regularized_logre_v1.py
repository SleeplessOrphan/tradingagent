"""Balanced L2 logistic regression with calibrated thresholds (weak-to-medium regularisation)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    name = "balanced_logreg_c015"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.54,
        "down_threshold": 0.46,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 30,
        "min_dte": 22,
        "max_dte": 38,
        "hold_days": 7,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.45,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.025,
        "size_by_confidence": False,
        "max_open_positions": 6,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.C = 0.15
        self.clf = None
        self.mu = None
        self.sd = None
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        X = train[FEATURES].to_numpy(dtype=float)
        y = train["y"].to_numpy(dtype=float)
        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X = X[mask]
        y = y[mask].astype(int)
        if len(y) < 500 or len(np.unique(y)) < 2:
            self.fitted = False
            return self
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-12] = 1.0
        Z = np.clip((X - self.mu) / self.sd, -10.0, 10.0)
        self.clf = LogisticRegression(
            C=self.C, penalty="l2", class_weight="balanced",
            solver="lbfgs", max_iter=1000, random_state=7,
        )
        self.clf.fit(Z, y)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        if not self.fitted:
            return np.full(n, 0.5)
        X = rows[FEATURES].to_numpy(dtype=float)
        Z = (X - self.mu) / self.sd
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
        Z = np.clip(Z, -10.0, 10.0)
        return self.clf.predict_proba(Z)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
