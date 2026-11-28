"""Challenger v2: shallow LightGBM forecast, moderately OTM debit spreads with a looser entry filter."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "otm_debit_lgbm"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.52,
        "down_threshold": 0.48,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.01,
        "spread_width_pct": 0.03,
        "target_dte": 30,
        "min_dte": 25,
        "max_dte": 38,
        "hold_days": 10,
        "profit_take_pct": 0.8,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 6,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=10.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=FEATURES)
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows):
        if not self.fitted:
            return np.full(len(rows), 0.5)
        X = rows[FEATURES].astype(float)
        p = self.clf.predict_proba(X)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
