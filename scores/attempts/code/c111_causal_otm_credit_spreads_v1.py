"""Challenger variant 1: causal OTM credit spreads on a regularised LightGBM model.

The champion's exact model source was not available to the coder, so this uses the
same FEATURES plus a causal volatility-percentile feature, computed from training rows only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "otm_credit_theta_base"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "direction": "both",
        "structure": "credit",
        "strike_offset_pct": 0.025,
        "spread_width_pct": 0.03,
        "target_dte": 30,
        "min_dte": 24,
        "max_dte": 38,
        "hold_days": 10,
        "profit_take_pct": 0.5,
        "stop_loss_pct": 0.8,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.15,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1, deterministic=True,
        )
        self._vol_sorted = np.array([0.0])
        self.fitted = False

    def _design(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[FEATURES].astype(float).copy()
        v = rows["vol_20"].to_numpy(dtype=float)
        n = len(self._vol_sorted)
        pct = np.searchsorted(self._vol_sorted, v, side="right") / max(n, 1)
        pct = np.where(np.isnan(v), np.nan, pct)
        X["vol_pct"] = pct
        return X

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        vols = train["vol_20"].to_numpy(dtype=float)
        vols = vols[np.isfinite(vols)]
        self._vol_sorted = np.sort(vols) if len(vols) else np.array([0.0])
        X = self._design(train)
        self.clf.fit(X, train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = self._design(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
