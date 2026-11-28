"""Delta-harvest debit spreads, tight setting: stronger entry filter, deeper ITM strike, longer hold."""
from agent.models.lgbm import LightGBMModel


class Challenger:
    name = "delta_harvest_tight"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": -0.01,
        "spread_width_pct": 0.03,
        "target_dte": 28,
        "min_dte": 21,
        "max_dte": 35,
        "hold_days": 7,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.40,
        "max_debit_to_width": 0.75,
        "max_premium_pct": 0.05,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 3,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.model = LightGBMModel()

    def fit(self, data, as_of=None):
        self.model.fit(data, as_of)
        return self

    def predict_proba(self, rows):
        return self.model.predict_proba(rows)

    def forecast(self, rows):
        return self.model.forecast(rows)
