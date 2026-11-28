import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    name = "atm_spread_medium"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": -0.008,
        "spread_width_pct": 0.03,
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 40,
        "hold_days": 7,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.50,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = None
        self.fill = None
        self.mu = None
        self.sd = None

    def _transform(self, df):
        X = df[FEATURES].astype(float).to_numpy()
        X = np.where(np.isnan(X), self.fill, X)
        return (X - self.mu) / self.sd

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        X = train[FEATURES].astype(float).to_numpy()
        y = train["y"].astype(int).to_numpy()
        if len(y) < 500 or np.unique(y).size < 2:
            self.clf = None
            return self
        with np.errstate(all="ignore"):
            fill = np.nanmedian(X, axis=0)
        fill = np.where(np.isnan(fill), 0.0, fill)
        self.fill = fill
        Xf = np.where(np.isnan(X), self.fill, X)
        self.mu = Xf.mean(axis=0)
        self.sd = Xf.std(axis=0) + 1e-12
        Z = (Xf - self.mu) / self.sd
        self.clf = LogisticRegression(C=0.5, max_iter=2000, random_state=7)
        self.clf.fit(Z, y)
        return self

    def predict_proba(self, rows):
        n = len(rows)
        if self.clf is None:
            return np.full(n, 0.5)
        Z = self._transform(rows)
        return np.clip(self.clf.predict_proba(Z)[:, 1], 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
