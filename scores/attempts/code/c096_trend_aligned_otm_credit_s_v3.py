"""Trend-aligned OTM credit spreads (strong filter, higher conviction).

Base classifier: LightGBM stand-in for champion c040. Trend gate: bull put entries
need close at least 2% above SMA50 (gap_sma50 > 0.02); bear call entries need close
at least 2% below SMA50. Conviction thresholds raised to 0.60 / 0.40. Blocked signals
are neutralised to p=0.5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "trend_gate_strong"
    version = "v1"
    retrain_every = 21
    strategy = {
        "structure": "credit",
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "strike_offset_pct": 0.04,
        "spread_width_pct": 0.05,
        "target_dte": 30,
        "min_dte": 25,
        "max_dte": 35,
        "hold_days": 10,
        "profit_take_pct": 0.5,
        "stop_loss_pct": 0.75,
        "risk_per_trade_pct": 0.01,
        "min_credit_to_width": 0.15,
    }

    UP_T = 0.60
    DN_T = 0.40
    TREND_TOL = 0.02  # bull allowed if gap_sma50 > 0.02; bear allowed if gap_sma50 < -0.02

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float)
        gap = rows["gap_sma50"].to_numpy(dtype=float)
        tol = self.TREND_TOL
        bull_blocked = (p >= self.UP_T) & ~(gap > tol)
        bear_blocked = (p <= self.DN_T) & ~(gap < -tol)
        p = np.where(bull_blocked | bear_blocked, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
