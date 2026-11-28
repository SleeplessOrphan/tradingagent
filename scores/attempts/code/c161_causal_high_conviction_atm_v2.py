"""Variant B: stronger conviction filter, confidence-scaled sizing, same ATM debit structure."""
from agent.model import Forecast
from agent.models.lgbm import LightGBMModel


class Challenger:
    name = "causal_debit_b"
    version = "v2"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.62,
        "down_threshold": 0.38,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 32,
        "min_dte": 24,
        "max_dte": 38,
        "hold_days": 9,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.45,
        "max_debit_to_width": 0.75,
        "max_premium_pct": 0.05,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.model = LightGBMModel(seed=7)

    def fit(self, data, as_of=None):
        self.model.fit(data, as_of=as_of)
        return self

    def predict_proba(self, rows):
        return self.model.predict_proba(rows)

    def forecast(self, rows):
        return self.model.forecast(rows)
