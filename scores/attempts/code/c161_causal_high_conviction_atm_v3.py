"""Variant C: looser entry, wider spread, shorter hold and tighter causal exits."""
from agent.model import Forecast
from agent.models.lgbm import LightGBMModel


class Challenger:
    name = "causal_debit_c"
    version = "v3"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.04,
        "target_dte": 32,
        "min_dte": 24,
        "max_dte": 38,
        "hold_days": 7,
        "profit_take_pct": 0.40,
        "stop_loss_pct": 0.35,
        "max_debit_to_width": 0.75,
        "max_premium_pct": 0.05,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 3,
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
