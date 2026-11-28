"""Conservative OTM credit spreads with halved sizing (medium setting, as specified)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast
from lightgbm import LGBMClassifier


class Challenger:
    name = "otm_credit_halved_medium"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.54,
        "down_threshold": 0.46,
        "direction": "both",
        "structure": "credit",
        "strike_offset_pct": 0.035,
        "spread_width_pct": 0.04,
        "target_dte": 30,
        "min_dte": 25,
        "max_dte": 35,
        "hold_days": 10,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.75,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.15,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            self.fitted = False
            return self
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), 0.5)
        return self.clf.predict_proba(rows[FEATURES])[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
