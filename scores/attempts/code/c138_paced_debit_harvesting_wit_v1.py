"""Challenger A: logistic forecast on the champion feature set, paced debit spreads with profit take and stop loss."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "paced_harvest_base"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.035,
        "target_dte": 35,
        "min_dte": 28,
        "max_dte": 42,
        "hold_days": 9,
        "profit_take_pct": 0.65,
        "stop_loss_pct": 0.60,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    _C = 1.0

    def __init__(self):
        self.coef = np.zeros(len(FEATURES))
        self.intercept = 0.0
        self.mean = np.zeros(len(FEATURES))
        self.scale = np.ones(len(FEATURES))
        self.medians = np.zeros(len(FEATURES))
        self.fitted = False

    def _clean(self, X: np.ndarray) -> np.ndarray:
        X = np.where(np.isfinite(X), X, self.medians)
        return X

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        from sklearn.linear_model import LogisticRegression

        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) < 500:
            raise ValueError("not enough training data")

        X = train[FEATURES].astype(float).to_numpy()
        y = train["y"].astype(int).to_numpy()

        finite = np.where(np.isfinite(X), X, np.nan)
        with np.errstate(all="ignore"):
            med = np.nanmedian(finite, axis=0)
        self.medians = np.where(np.isfinite(med), med, 0.0)
        X = self._clean(X)

        self.mean = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale = np.where(sd > 1e-12, sd, 1.0)
        Z = (X - self.mean) / self.scale

        if np.unique(y).size < 2:
            self.coef = np.zeros(len(FEATURES))
            p = min(max(float(y.mean()), 1e-4), 1 - 1e-4)
            self.intercept = float(np.log(p / (1 - p)))
        else:
            clf = LogisticRegression(C=self._C, max_iter=500, random_state=7)
            clf.fit(Z, y)
            self.coef = clf.coef_.ravel()
            self.intercept = float(clf.intercept_[0])

        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows[FEATURES].astype(float).to_numpy()
        X = self._clean(X)
        Z = (X - self.mean) / self.scale
        logit = Z @ self.coef + self.intercept
        p = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
