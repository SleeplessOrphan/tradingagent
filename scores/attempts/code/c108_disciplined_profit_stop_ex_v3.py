from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    name = "c040_profit_stop_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.58,
        "down_threshold": 0.42,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.04,
        "target_dte": 35,
        "min_dte": 28,
        "max_dte": 45,
        "hold_days": 7,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.30,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": False,
        "max_open_positions": 6,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = None
        self.med = None
        self.mu = None
        self.sd = None
        self.fitted = False

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan).to_numpy()
        X = np.where(np.isfinite(X), X, self.med)
        Z = (X - self.mu) / self.sd
        return np.clip(Z, -5.0, 5.0)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        X = train[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        keep = X.notna().all(axis=1).to_numpy()
        X = X[keep]
        y = train["y"].to_numpy()[keep].astype(int)
        if len(y) < 500 or len(np.unique(y)) < 2:
            raise ValueError("not enough training data")
        Xv = X.to_numpy()
        self.med = np.median(Xv, axis=0)
        self.mu = Xv.mean(axis=0)
        self.sd = Xv.std(axis=0) + 1e-12
        Z = np.clip((Xv - self.mu) / self.sd, -5.0, 5.0)
        self.clf = LogisticRegression(C=0.1, max_iter=2000, random_state=7)
        self.clf.fit(Z, y)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        Z = self._transform(rows)
        return self.clf.predict_proba(Z)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
