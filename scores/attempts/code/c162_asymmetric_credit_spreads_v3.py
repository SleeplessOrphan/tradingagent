"""Asymmetric credit-spread challenger, variant C (stronger filtering, wider strikes).

Forecast model: LightGBM on the standard feature set.
Entries: bullish (p_up >= 0.55) sells a put credit spread, bearish (p_up <= 0.35)
sells a call credit spread. Strikes sit further out for extra cushion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast
from agent.models.lgbm import LightGBMModel


class Challenger:
    name = "asym_credit_strong"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.55,
        "down_threshold": 0.35,
        "direction": "both",
        "structure": "credit",
        "strike_offset_pct": 0.04,
        "spread_width_pct": 0.03,
        "target_dte": 30,
        "min_dte": 22,
        "max_dte": 36,
        "hold_days": 8,
        "profit_take_pct": 0.55,
        "stop_loss_pct": 0.50,
        "max_debit_to_width": 0.75,
        "max_premium_pct": 0.05,
        "min_credit_to_width": 0.12,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 4,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.model = LightGBMModel(seed=7)
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        self.model.fit(data, as_of)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return np.clip(np.asarray(self.model.predict_proba(rows), dtype=float), 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
