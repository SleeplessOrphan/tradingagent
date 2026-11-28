"""Concurrency-limited debit spreads, confidence-scaled sizing, trailing-volatility percentile feature."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "conc_conf_strong"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.04,
        "target_dte": 35,
        "min_dte": 28,
        "max_dte": 42,
        "hold_days": 10,
        "profit_take_pct": 0.70,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": True,
        "max_open_positions": 4,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.vol_pct = {}
        self.fitted = False

    @staticmethod
    def _vol_pct(data: pd.DataFrame) -> dict:
        # trailing 252-day percentile rank of vol_20 per symbol; each value uses only that row and its past
        df = data[["date", "symbol", "vol_20"]].sort_values(["symbol", "date"]).copy()
        df["vp"] = df.groupby("symbol")["vol_20"].transform(
            lambda s: s.rolling(252, min_periods=60).rank(pct=True)
        )
        return {(s, d): v for s, d, v in zip(df["symbol"], df["date"], df["vp"])}

    def _X(self, df: pd.DataFrame, pct: dict) -> np.ndarray:
        base = df[FEATURES].to_numpy(dtype=float)
        vp = np.array([pct.get((s, d), np.nan) for s, d in zip(df["symbol"], df["date"])], dtype=float)
        vp = np.where(np.isfinite(vp), vp, 0.5)
        return np.column_stack([base, vp])

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        self.vol_pct = self._vol_pct(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = self._X(train, self.vol_pct)
        self.clf.fit(X, train["y"].astype(int).to_numpy())
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = self._X(rows, self.vol_pct)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
