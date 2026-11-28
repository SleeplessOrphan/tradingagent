from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "otm_credit_strict"
    version = "v1"
    retrain_every = 63
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.58,
        "down_threshold": 0.42,
        "direction": "both",
        "structure": "credit",
        "strike_offset_pct": 0.035,
        "spread_width_pct": 0.05,
        "target_dte": 30,
        "min_dte": 25,
        "max_dte": 35,
        "hold_days": 15,
        "profit_take_pct": 0.6,
        "stop_loss_pct": 0.75,
        "min_credit_to_width": 0.15,
        "risk_per_trade_pct": 0.025,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 3,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=400, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
            reg_lambda=10.0, random_state=11, n_jobs=1, verbose=-1,
        )
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            self.fitted = False
            return self
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), 0.5)
        return self.clf.predict_proba(rows[FEATURES])[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
