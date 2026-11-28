"""Calibrated OTM credit spread, weaker filtering variant (more trades, closer strikes)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.models.lgbm import LightGBMModel


class Challenger:
    name = "otm_credit_weaker"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.53,
        "down_threshold": 0.47,
        "direction": "both",
        "structure": "credit",
        "strike_offset_pct": 0.02,
        "spread_width_pct": 0.03,
        "target_dte": 28,
        "min_dte": 21,
        "max_dte": 35,
        "hold_days": 7,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.45,
        "max_debit_to_width": 0.75,
        "max_premium_pct": 0.05,
        "min_credit_to_width": 0.12,
        "risk_per_trade_pct": 0.020,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 3,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.m = LightGBMModel(seed=7)

    def fit(self, data, as_of=None) -> "Challenger":
        self.m.fit(data, as_of=as_of)
        return self

    def predict_proba(self, rows) -> np.ndarray:
        return self.m.predict_proba(rows)

    def forecast(self, rows):
        return self.m.forecast(rows)
