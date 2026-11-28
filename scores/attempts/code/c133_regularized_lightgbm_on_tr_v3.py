"""Challenger C: same regularised LightGBM, stronger filtering with tighter entries, profit and stop exits, and confidence sizing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import Forecast

# Closest available columns to the spec's signals (no 10d return or vol percentile column exists).
FEATS = ["ret_1", "ret_5", "ret_20", "sma10_vs_50", "vol_20", "vol_ratio", "rsi_14"]


class Challenger:
    name = "vol_mom_lgbm_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.6,
        "down_threshold": 0.4,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.04,
        "target_dte": 30,
        "min_dte": 24,
        "max_dte": 36,
        "hold_days": 8,
        "profit_take_pct": 0.5,
        "stop_loss_pct": 0.5,
        "max_debit_to_width": 0.7,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 4,
        "max_new_trades_per_day": 1,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            max_depth=3, num_leaves=7, min_child_samples=50, learning_rate=0.03,
            n_estimators=80, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
            reg_alpha=0.1, reg_lambda=1.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.base_rate = 0.5
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) < 500 or train["y"].nunique() < 2:
            self.base_rate = float(train["y"].mean()) if len(train) else 0.5
            self.fitted = False
            return self
        self.clf.fit(train[FEATS], train["y"].astype(int))
        self.base_rate = float(train["y"].mean())
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), self.base_rate)
        return self.clf.predict_proba(rows[FEATS])[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
