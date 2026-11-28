"""Challenger A: logistic forecast with trailing-vol percentile, 38-DTE debit spreads."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    name = "ext_dte_theta_a"
    version = "v1"
    retrain_every = 21
    strategy = {
        "target_dte": 38,
        "min_dte": 30,
        "max_dte": 45,
        "hold_days": 10,
        "spread_width_pct": 0.03,
        "risk_per_trade_pct": 0.02,
        "max_open_positions": 5,
        "up_threshold": 0.58,
        "down_threshold": 0.42,
    }

    def __init__(self):
        self.clf = LogisticRegression(C=0.1, max_iter=1000, random_state=7)
        self.mu = None
        self.sd = None
        self.vol_sorted = None
        self.fitted = False

    def _design(self, rows: pd.DataFrame) -> np.ndarray:
        raw = rows[FEATURES].to_numpy(dtype=float)
        raw = np.where(np.isfinite(raw), raw, self.mu)
        z = (raw - self.mu) / self.sd
        vol = rows["vol_20"].to_numpy(dtype=float)
        vol = np.where(np.isfinite(vol), vol, float(np.median(self.vol_sorted)))
        pct = np.searchsorted(self.vol_sorted, vol, side="right") / len(self.vol_sorted)
        return np.column_stack([z, pct - 0.5])

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=FEATURES)
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = train[FEATURES].to_numpy(dtype=float)
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        self.vol_sorted = np.sort(train["vol_20"].to_numpy(dtype=float))
        self.clf.fit(self._design(train), train["y"].astype(int).to_numpy())
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), 0.5)
        return self.clf.predict_proba(self._design(rows))[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
