"""Calibrated OTM credit spreads with balanced scaling (medium setting, per planner spec)."""
import numpy as np
import pandas as pd

from agent.model import FEATURES, EVENT_FEATURES, PRICE_COLUMNS, Forecast
from agent.models.lgbm import LightGBMModel


class Challenger:
    name = "otm_credit_balanced"
    version = "v1"
    retrain_every = 21
    strategy = {
        "structure": "credit",
        "up_threshold": 0.57,
        "down_threshold": 0.43,
        "strike_offset_pct": 0.04,
        "spread_width_pct": 0.03,
        "target_dte": 28,
        "min_dte": 21,
        "max_dte": 35,
        "hold_days": 7,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.40,
        "min_credit_to_width": 0.14,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "risk_per_trade_pct": 0.018,
    }

    def __init__(self):
        self.model = LightGBMModel(seed=7)

    def fit(self, data, as_of=None):
        self.model.fit(data, as_of=as_of)
        return self

    def predict_proba(self, rows):
        return np.asarray(self.model.predict_proba(rows), dtype=float)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
