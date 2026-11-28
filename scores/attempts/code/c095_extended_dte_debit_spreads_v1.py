"""Extended-DTE debit spread challenger (medium filter).

Forecast: small regularised LightGBM classifier on the standard features, refit on
rows whose label is known by the as_of date. Strategy: 42-DTE debit verticals with
a 3% wide spread and a 10-day hold, sized at 2% risk with at most 6 open positions.
"""
import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "ext_dte_debit_mid"
    version = "v1"
    retrain_every = 21
    strategy = {
        "structure": "debit",
        "up_threshold": 0.57,
        "down_threshold": 0.43,
        "direction": "both",
        "spread_width_pct": 0.03,
        "strike_offset_pct": 0.0,
        "target_dte": 42,
        "min_dte": 35,
        "max_dte": 50,
        "hold_days": 10,
        "profit_take_pct": None,
        "stop_loss_pct": None,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 6,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1, deterministic=True,
            force_row_wise=True,
        )
        self.fitted = False

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) < 500 or train["y"].nunique() < 2:
            self.fitted = False
            return self
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows):
        if not self.fitted:
            return np.full(len(rows), 0.5)
        p = self.clf.predict_proba(rows[FEATURES])[:, 1]
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
