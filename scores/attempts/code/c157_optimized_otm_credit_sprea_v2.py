"""Variant B: credit spread on the planner's OTM idea, medium filter, calendar inputs in the model."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, EVENT_FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "otm_credit_medium"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 8,
        "up_threshold": 0.57,
        "down_threshold": 0.43,
        "direction": "both",
        "structure": "credit",
        "strike_offset_pct": 0.03,
        "spread_width_pct": 0.04,
        "target_dte": 30,
        "min_dte": 22,
        "max_dte": 36,
        "hold_days": 8,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.60,
        "min_credit_to_width": 0.16,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": False,
        "max_open_positions": 4,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.cols = list(FEATURES) + list(EVENT_FEATURES)
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=11, n_jobs=1, verbose=-1,
        )
        self.fitted = False

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[self.cols], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows):
        return self.clf.predict_proba(rows[self.cols])[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
