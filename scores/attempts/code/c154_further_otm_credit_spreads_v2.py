"""Challenger B: same model, stricter entry filter and tighter exposure for the OTM credit spread idea."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "otm_credit_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "structure": "credit",
        "up_threshold": 0.58,
        "down_threshold": 0.42,
        "direction": "both",
        "strike_offset_pct": 0.05,
        "spread_width_pct": 0.03,
        "target_dte": 28,
        "min_dte": 20,
        "max_dte": 35,
        "hold_days": 6,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.35,
        "min_credit_to_width": 0.25,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": True,
        "max_open_positions": 3,
        "max_new_trades_per_day": 1,
        "daily_loss_stop_pct": 0.03,
    }

    _COLS = FEATURES + ["vol_pct"]

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self._vol_map = None
        self.fitted = False

    @staticmethod
    def _vol_pct(data: pd.DataFrame) -> pd.DataFrame:
        # causal trailing percentile of 20-day vol within each symbol (window looks backward only)
        d = data[["date", "symbol", "vol_20"]].sort_values(["symbol", "date"]).copy()
        d["vol_pct"] = d.groupby("symbol")["vol_20"].transform(
            lambda s: s.rolling(252, min_periods=60).rank(pct=True)
        )
        return d[["date", "symbol", "vol_pct"]].drop_duplicates(["date", "symbol"])

    def _with_vol(self, rows: pd.DataFrame) -> pd.DataFrame:
        if self._vol_map is None:
            out = rows.copy()
            out["vol_pct"] = np.nan
            return out
        return rows.merge(self._vol_map, on=["date", "symbol"], how="left")

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        self._vol_map = self._vol_pct(data)
        full = self._with_vol(data)
        train = full.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[self._COLS], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("model not fitted")
        X = self._with_vol(rows)[self._COLS]
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
