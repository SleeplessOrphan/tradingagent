"""Challenger: trailing-volatility-percentile LightGBM model with extended-DTE debit spreads (weaker filter, wider stop)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "ext_dte_vol_pct_loose"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 40,
        "min_dte": 32,
        "max_dte": 45,
        "hold_days": 9,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.90,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 3,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.cols = list(FEATURES) + ["vol_pct"]
        self.vol_sorted = np.array([0.5])
        self.fitted = False

    def _vol_pct(self, values) -> np.ndarray:
        v = np.asarray(values, dtype=float)
        n = len(self.vol_sorted)
        out = np.searchsorted(self.vol_sorted, v, side="right") / max(n, 1)
        out = np.where(np.isnan(v), np.nan, out)
        return out

    def _matrix(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[FEATURES].astype(float).copy()
        X["vol_pct"] = self._vol_pct(rows["vol_20"].values)
        return X[self.cols]

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        vol = train["vol_20"].astype(float).dropna().values
        self.vol_sorted = np.sort(vol) if len(vol) > 0 else np.array([0.5])
        X = self._matrix(train)
        self.clf.fit(X, train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), 0.5)
        return self.clf.predict_proba(self._matrix(rows))[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
