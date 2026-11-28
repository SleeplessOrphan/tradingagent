from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "otm_credit_logit"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "direction": "both",
        "structure": "credit",
        "strike_offset_pct": 0.03,
        "spread_width_pct": 0.04,
        "target_dte": 30,
        "min_dte": 25,
        "max_dte": 35,
        "hold_days": 10,
        "profit_take_pct": 0.5,
        "stop_loss_pct": 1.0,
        "min_credit_to_width": 0.15,
        "risk_per_trade_pct": 0.03,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        from sklearn.linear_model import LogisticRegression

        self.clf = LogisticRegression(C=0.1, max_iter=1000)
        self.mu = None
        self.sd = None
        self.fitted = False

    def _transform(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows[FEATURES].to_numpy(dtype=float)
        X = (X - self.mu) / self.sd
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            self.fitted = False
            return self
        X = train[FEATURES].to_numpy(dtype=float)
        self.mu = np.nanmean(X, axis=0)
        self.mu = np.nan_to_num(self.mu, nan=0.0)
        self.sd = np.nanstd(X, axis=0)
        self.sd = np.nan_to_num(self.sd, nan=1.0) + 1e-12
        Xs = np.nan_to_num((X - self.mu) / self.sd, nan=0.0, posinf=0.0, neginf=0.0)
        y = train["y"].to_numpy().astype(int)
        self.clf.fit(Xs, y)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), 0.5)
        return self.clf.predict_proba(self._transform(rows))[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
