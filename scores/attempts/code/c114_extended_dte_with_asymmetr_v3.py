"""Forecast: LightGBM on the agent's standard features (deterministic, seeded).
Strategy: strict-filter extended DTE debit spreads, longer DTE, high profit-take, confidence sizing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "vol_dte_strict"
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
        "target_dte": 40,
        "min_dte": 30,
        "max_dte": 45,
        "hold_days": 10,
        "profit_take_pct": 0.8,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.025,
        "size_by_confidence": True,
        "max_open_positions": 8,
        "max_new_trades_per_day": 3,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=4, verbose=-1,
        )
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(rows[FEATURES])[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
