"""Patient 38 DTE debit profit harvest, stronger filter.

Forecast: LightGBM on the base FEATURES plus a per-symbol trailing volatility percentile
(training-only reference, so no future leakage).
Strategy: stricter entry thresholds (fewer, higher-conviction trades), 38-DTE debit spreads,
10-day hold, 75% profit take, confidence sizing, at most 2 new trades per day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "patient38_c"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.62,
        "down_threshold": 0.38,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 38,
        "min_dte": 30,
        "max_dte": 45,
        "hold_days": 10,
        "profit_take_pct": 0.75,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 6,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1, deterministic=True,
        )
        self.vol_ref = {}
        self.fitted = False

    def _vol_pct(self, df: pd.DataFrame) -> np.ndarray:
        out = np.full(len(df), 0.5)
        vols = df["vol_20"].to_numpy(dtype=float)
        syms = df["symbol"].to_numpy()
        for s in np.unique(syms):
            ref = self.vol_ref.get(s)
            if ref is None or len(ref) == 0:
                continue
            m = syms == s
            v = vols[m]
            r = np.searchsorted(ref, v, side="right") / len(ref)
            r = np.where(np.isnan(v), 0.5, r)
            out[m] = r
        return out

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        base = df[FEATURES].astype(float).to_numpy()
        pct = self._vol_pct(df).reshape(-1, 1)
        return np.hstack([base, pct])

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.vol_ref = {
            s: np.sort(g["vol_20"].dropna().to_numpy(dtype=float))
            for s, g in train.groupby("symbol")
        }
        self.clf.fit(self._X(train), train["y"].astype(int).to_numpy())
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self._X(rows))[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
