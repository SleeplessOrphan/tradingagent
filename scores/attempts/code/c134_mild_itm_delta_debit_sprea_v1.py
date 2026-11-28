from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "itm_debit_harvest_a"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.56,
        "down_threshold": 0.44,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": -0.008,
        "spread_width_pct": 0.035,
        "target_dte": 28,
        "min_dte": 22,
        "max_dte": 35,
        "hold_days": 7,
        "profit_take_pct": 0.55,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LogisticRegression(C=0.1, max_iter=500, random_state=7)
        self.mu = None
        self.sd = None
        self.fitted = False

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        X = frame[FEATURES].to_numpy(dtype=float)
        Z = (X - self.mu) / self.sd
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(Z, -10.0, 10.0)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        X = train[FEATURES].to_numpy(dtype=float)
        y = train["y"].to_numpy()
        mask = np.all(np.isfinite(X), axis=1)
        X = X[mask]
        y = y[mask].astype(int)
        if len(y) < 500 or np.unique(y).size < 2:
            self.fitted = False
            return self
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-12
        Z = np.clip((X - self.mu) / self.sd, -10.0, 10.0)
        self.clf.fit(Z, y)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), 0.5)
        return self.clf.predict_proba(self._design(rows))[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
