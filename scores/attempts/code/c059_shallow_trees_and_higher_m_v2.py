"""Shallow LightGBM (depth 3, 8 leaves, min_child_samples 50) with a per-symbol
trailing-volatility stand-aside at the 80th percentile (medium filter, planner spec)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "shallow_lgbm_vol_p80"
    version = "v1"
    retrain_every = 21

    VOL_Q = 0.80  # stand aside when vol_20 is above this quantile of the symbol's training history

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=100, learning_rate=0.03, num_leaves=8, max_depth=3,
            min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.vol_thr = {}
        self.vol_default = np.inf
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))

        vol = train.dropna(subset=["vol_20"])
        self.vol_default = float(vol["vol_20"].quantile(self.VOL_Q))
        per_symbol = vol.groupby("symbol")["vol_20"].quantile(self.VOL_Q)
        self.vol_thr = {str(k): float(v) for k, v in per_symbol.items()}
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        thr = (
            rows["symbol"].astype(str).map(self.vol_thr)
            .fillna(self.vol_default).to_numpy(dtype=float)
        )
        vol = rows["vol_20"].to_numpy(dtype=float)
        stand_aside = vol > thr  # NaN comparisons are False, so unknown vol keeps the model's view
        p = np.where(stand_aside, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
