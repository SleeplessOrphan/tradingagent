import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    name = "c147_risk_bounded_mid_dte_debit"
    version = "v3"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.52,
        "down_threshold": 0.48,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 35,
        "min_dte": 28,
        "max_dte": 42,
        "hold_days": 10,
        "profit_take_pct": 0.60,
        "stop_loss_pct": 0.50,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 3,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf_ = None
        self.mean_ = np.zeros(len(FEATURES))
        self.scale_ = np.ones(len(FEATURES))
        self.fitted = False

    @staticmethod
    def _matrix(frame):
        # always build a fresh, writable copy; never modify the caller's data
        X = np.array(frame[FEATURES].to_numpy(dtype=float), copy=True)
        X[~np.isfinite(X)] = np.nan
        return X

    def fit(self, data, as_of=None):
        train = data[data["y"].notna()]
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        X = self._matrix(train)
        y = np.array(train["y"].to_numpy(dtype=float), copy=True)
        keep = np.all(np.isfinite(X), axis=1)
        X = np.array(X[keep], copy=True)
        y = np.array(y[keep], copy=True).astype(int)
        self.clf_ = None
        if len(y) < 500 or len(np.unique(y)) < 2:
            self.fitted = False
            return self
        mean = np.array(X.mean(axis=0), copy=True)
        std = np.array(X.std(axis=0), copy=True)
        std[std < 1e-12] = 1.0
        Z = (X - mean) / std
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=7)
        clf.fit(Z, y)
        self.clf_ = clf
        self.mean_ = mean
        self.scale_ = std
        self.fitted = True
        return self

    def predict_proba(self, rows):
        X = self._matrix(rows)
        if X.shape[0] == 0:
            return np.zeros(0)
        X = np.where(np.isfinite(X), X, self.mean_)
        if self.clf_ is None:
            return np.full(X.shape[0], 0.5)
        Z = (X - self.mean_) / self.scale_
        p = self.clf_.predict_proba(Z)[:, 1]
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi))
                for s, d, pi in zip(rows["symbol"], rows["date"], p)]
