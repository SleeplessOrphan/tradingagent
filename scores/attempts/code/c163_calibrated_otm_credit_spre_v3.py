"""Calibrated OTM credit spread, stronger filtering variant (fewer, more confident, further OTM)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.models.lgbm import LightGBMModel


class Challenger:
    name = "otm_credit_stronger"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "credit",
        "strike_offset_pct": 0.04,
        "spread_width_pct": 0.03,
        "target_dte": 28,
        "min_dte": 21,
        "max_dte": 35,
        "hold_days": 7,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.40,
        "max_debit_to_width": 0.75,
        "max_premium_pct": 0.05,
        "min_credit_to_width": 0.15,
        "risk_per_trade_pct": 0.020,
        "size_by_confidence": True,
        "max_open_positions": 4,
        "max_new_trades_per_day": 1,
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
