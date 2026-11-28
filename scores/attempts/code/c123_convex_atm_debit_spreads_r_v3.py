"""Vol-percentile logistic model with ATM convex debit spreads (loose filtering, longer hold)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    name = "convex_atm_loose"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.53,
        "down_threshold": 0.47,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.04,
        "target_dte": 30,
        "min_dte": 24,
        "max_dte": 36,
        "hold_days": 7,
        "profit_take_pct": 0.60,
        "stop_loss_pct": 0.50,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": False,
        "max_open_positions": 8,
        "max_new_trades_per_day": 4,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LogisticRegression(C=0.1, max_iter=500, random_state=7)
        self.mu = None
        self.sd = None
        self.vol_ref = None
        self.fitted = False

    def _design(self, df):
        X = df[FEATURES].to_numpy(dtype=float)
        X = np.where(np.isfinite(X), X, 0.0)
        X = (X - self.mu) / self.sd
        vol = df["vol_20"].to_numpy(dtype=float)
        ref = self.vol_ref
        pct = np.searchsorted(ref, np.where(np.isfinite(vol), vol, 0.0), side="right") / len(ref)
        pct = np.where(np.isfinite(vol), pct, 0.5)
        return np.column_stack([X, pct - 0.5])

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            self.fitted = False
            return self
        Xraw = train[FEATURES].to_numpy(dtype=float)
        Xraw = np.where(np.isfinite(Xraw), Xraw, 0.0)
        self.mu = Xraw.mean(axis=0)
        sd = Xraw.std(axis=0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        vol = train["vol_20"].to_numpy(dtype=float)
        vol = vol[np.isfinite(vol)]
        self.vol_ref = np.sort(vol) if len(vol) > 0 else np.array([0.0])
        X = self._design(train)
        self.clf.fit(X, train["y"].astype(int).to_numpy())
        self.fitted = True
        return self

    def predict_proba(self, rows):
        if not self.fitted:
            return np.full(len(rows), 0.5)
        X = self._design(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
