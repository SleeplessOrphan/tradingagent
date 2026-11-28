"""Challenger: regularised LightGBM with trailing-volatility stand-aside (stronger setting)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "reg_lgbm_vol_strong"
    version = "v1"
    retrain_every = 21

    VOL_QUANTILE = 0.70  # stand aside in the upper 30% of trailing volatility

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=120, subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
            reg_lambda=10.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.vol_cut = np.inf
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        vol = train["vol_20"].dropna()
        self.vol_cut = float(vol.quantile(self.VOL_QUANTILE)) if len(vol) else np.inf
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        vol = rows["vol_20"].to_numpy(dtype=float)
        stand_aside = np.isfinite(vol) & (vol > self.vol_cut)
        p = np.where(stand_aside, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
