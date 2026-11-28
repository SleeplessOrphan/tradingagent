"""Volatility-interaction logistic model (strong filtering) with confidence-sized debit spreads."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    name = "volint_logit_strong"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.6,
        "down_threshold": 0.4,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 35,
        "min_dte": 28,
        "max_dte": 42,
        "hold_days": 10,
        "profit_take_pct": 0.65,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 4,
        "max_new_trades_per_day": 3,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LogisticRegression(C=0.1, max_iter=1000, random_state=7)
        self.scaler = StandardScaler()
        self.vol_ref = np.array([0.0, 1.0])
        self.fitted = False

    def _raw(self, rows):
        X = rows[FEATURES].astype(float).to_numpy()
        vol = rows["vol_20"].astype(float).to_numpy()
        pct = np.searchsorted(self.vol_ref, vol, side="right") / float(len(self.vol_ref))
        pct = np.where(np.isfinite(vol), pct, 0.5)
        r5 = np.nan_to_num(rows["ret_5"].astype(float).to_numpy())
        r20 = np.nan_to_num(rows["ret_20"].astype(float).to_numpy())
        inter = np.column_stack([r5 * pct, r20 * pct, pct])
        Z = np.hstack([X, inter])
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

    def _design(self, rows):
        return self.scaler.transform(self._raw(rows))

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        v = train["vol_20"].astype(float).to_numpy()
        v = np.sort(v[np.isfinite(v)])
        self.vol_ref = v
        Z = self._raw(train)
        self.scaler = StandardScaler().fit(Z)
        self.clf = LogisticRegression(C=0.1, max_iter=1000, random_state=7)
        self.clf.fit(self.scaler.transform(Z), train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows):
        return self.clf.predict_proba(self._design(rows))[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
