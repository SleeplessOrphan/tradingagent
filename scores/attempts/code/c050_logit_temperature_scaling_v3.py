"""Challenger: LightGBM with stronger logit temperature scaling and a strict volatility stand-aside rule."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "logit_temp_strong"
    version = "v1"
    retrain_every = 21

    TEMPERATURE = 1.5
    VOL_CUT = 0.65

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.vol_ref = np.array([], dtype=float)
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        vol = train["vol_20"].to_numpy(dtype=float)
        vol = vol[np.isfinite(vol)]
        self.vol_ref = np.sort(vol)
        self.fitted = True
        return self

    def _vol_pct(self, v: np.ndarray) -> np.ndarray:
        n = len(self.vol_ref)
        if n == 0:
            return np.full(len(v), np.nan)
        return np.searchsorted(self.vol_ref, v, side="right") / n

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = np.clip(self.clf.predict_proba(rows[FEATURES])[:, 1], 1e-6, 1 - 1e-6)
        z = np.log(p / (1.0 - p)) / self.TEMPERATURE
        pc = 1.0 / (1.0 + np.exp(-z))
        vol = rows["vol_20"].to_numpy(dtype=float)
        pct = self._vol_pct(vol)
        stand = np.isfinite(vol) & np.isfinite(pct) & (pct > self.VOL_CUT)
        pc = np.where(stand, 0.5, pc)
        return np.clip(pc, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
