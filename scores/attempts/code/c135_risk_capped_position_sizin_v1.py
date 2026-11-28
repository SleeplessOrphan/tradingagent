from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "riskcap_vol_pct_medium"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.52,
        "down_threshold": 0.48,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.05,
        "target_dte": 30,
        "min_dte": 24,
        "max_dte": 38,
        "hold_days": 5,
        "profit_take_pct": None,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=4, verbose=-1,
            deterministic=True, force_row_wise=True,
        )
        self.vol_ref = None
        self.fitted = False

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        X = df[FEATURES].to_numpy(dtype=float)
        v = df["vol_20"].to_numpy(dtype=float)
        pct = np.searchsorted(self.vol_ref, v, side="right") / float(len(self.vol_ref))
        pct = np.where(np.isnan(v), 0.5, pct)
        return np.column_stack([X, pct])

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.vol_ref = np.sort(train["vol_20"].dropna().to_numpy(dtype=float))
        X = self._matrix(train)
        self.clf.fit(X, train["y"].astype(int).to_numpy())
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = self._matrix(rows)
        p = self.clf.predict_proba(X)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
