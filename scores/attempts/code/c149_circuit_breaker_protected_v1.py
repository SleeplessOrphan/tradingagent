import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "c040_volbrk_loose"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.04,
        "target_dte": 30,
        "min_dte": 24,
        "max_dte": 36,
        "hold_days": 8,
        "profit_take_pct": 0.55,
        "stop_loss_pct": 0.45,
        "max_debit_to_width": 0.65,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 3,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = None
        self.fitted = False

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=FEATURES)
        self.clf = None
        self.fitted = False
        if len(train) >= 500 and train["y"].nunique() >= 2:
            self.clf = LGBMClassifier(
                n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
                min_child_samples=200, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=5.0, random_state=7,
                n_jobs=1, verbose=-1,
            )
            self.clf.fit(train[FEATURES], train["y"].astype(int))
            self.fitted = True
        return self

    def predict_proba(self, rows):
        n = len(rows)
        if not self.fitted or self.clf is None:
            return np.full(n, 0.5)
        p = self.clf.predict_proba(rows[FEATURES])[:, 1]
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
