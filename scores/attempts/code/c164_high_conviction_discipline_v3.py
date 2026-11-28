"""High-conviction debit spreads, variant C (stronger filter, longer hold).

Model: LightGBM baseline (the planner's champion code is not provided here).
Strategy: ATM debit spreads, 0.62/0.38 entries (higher conviction), 9-day hold,
55% profit take, 40% stop, confidence-scaled sizing, 2 new trades per day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.models.lgbm import LightGBMModel


class Challenger:
    name = "hc_debit_strong"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.62,
        "down_threshold": 0.38,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 30,
        "min_dte": 22,
        "max_dte": 36,
        "hold_days": 9,
        "profit_take_pct": 0.55,
        "stop_loss_pct": 0.40,
        "max_debit_to_width": 0.75,
        "max_premium_pct": 0.05,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.025,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.model = LightGBMModel()

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        self.model.fit(data, as_of=as_of)
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(rows)

    def forecast(self, rows: pd.DataFrame):
        return self.model.forecast(rows)
