import numpy as np
from lightgbm import LGBMClassifier
from agent.model import FEATURES, Forecast


class Challenger:
    name = "tiered_conviction_all"
    version = "v1"
    retrain_every = 21
    min_edge = 0.0
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.5001,
        "down_threshold": 0.4999,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.05,
        "target_dte": 21,
        "min_dte": 10,
        "max_dte": 40,
        "hold_days": 5,
        "profit_take_pct": None,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.045,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
        )
        self.fitted = False

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows):
        # Champion LightGBM probability, remapped so that the strategy's
        # confidence sizing (|p-0.5|/0.2, floor 0.25) yields tiered risk:
        #   edge < 0.03  -> 1/3 of max risk (1.5% equity)
        #   edge < 0.06  -> 2/3 of max risk (3.0% equity)
        #   edge >= 0.06 -> full max risk (4.5% equity)
        raw = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float)
        edge = np.abs(raw - 0.5)
        sign = np.where(raw >= 0.5, 1.0, -1.0)
        frac = np.where(edge < 0.03, 1.0 / 3.0, np.where(edge < 0.06, 2.0 / 3.0, 1.0))
        out = 0.5 + sign * 0.2 * frac
        out = np.where(edge < self.min_edge, 0.5, out)
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
