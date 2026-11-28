"""Challenger v3: strongly regularised logistic model, wider OTM debit spreads with a stricter entry filter."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    name = "otm_debit_logit_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.56,
        "down_threshold": 0.44,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.02,
        "spread_width_pct": 0.04,
        "target_dte": 30,
        "min_dte": 25,
        "max_dte": 38,
        "hold_days": 6,
        "profit_take_pct": 0.6,
        "stop_loss_pct": 0.5,
        "max_debit_to_width": 0.6,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 6,
        "max_new_trades_per_day": 3,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=0.01, max_iter=500, random_state=7)
        self.fitted = False

    def _prep(self, rows):
        X = rows[FEATURES].to_numpy(dtype=float)
        return np.where(np.isfinite(X), X, 0.0)

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=FEATURES)
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = self._prep(train)
        self.scaler.fit(X)
        Xs = np.clip(self.scaler.transform(X), -5.0, 5.0)
        self.clf.fit(Xs, train["y"].astype(int).to_numpy())
        self.fitted = True
        return self

    def predict_proba(self, rows):
        if not self.fitted:
            return np.full(len(rows), 0.5)
        Xs = np.clip(self.scaler.transform(self._prep(rows)), -5.0, 5.0)
        p = self.clf.predict_proba(Xs)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
