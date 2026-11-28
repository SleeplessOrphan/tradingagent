"""Variant C: credit spread on the planner's OTM idea, stronger filter, confidence sizing, fewer trades."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, EVENT_FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "otm_credit_strong"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 8,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "credit",
        "strike_offset_pct": 0.035,
        "spread_width_pct": 0.035,
        "target_dte": 30,
        "min_dte": 22,
        "max_dte": 36,
        "hold_days": 10,
        "profit_take_pct": 0.60,
        "stop_loss_pct": 0.50,
        "min_credit_to_width": 0.14,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": True,
        "max_open_positions": 3,
        "max_new_trades_per_day": 1,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.cols = list(FEATURES) + list(EVENT_FEATURES)
        self.clf = LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=11, max_depth=3,
            min_child_samples=400, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_lambda=10.0, random_state=23, n_jobs=1, verbose=-1,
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
