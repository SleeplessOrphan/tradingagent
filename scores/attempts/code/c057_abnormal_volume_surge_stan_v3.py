"""Champion LightGBM with a volume-surge stand-aside filter (strong variant).

Raw volume is not in the data table, so the surge measure is the row's own
vol_ratio feature (computed from prices and volume up to that row's close).
Rows with vol_ratio above SURGE_MAX get p_up = 0.5, which is inside the
0.42-0.58 band, so no trade is taken on those rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "vol_surge_strong"
    version = "v1"
    retrain_every = 21

    SURGE_MAX = 2.0
    NEUTRAL = 0.5

    def __init__(self):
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
        surge = rows["vol_ratio"].to_numpy(dtype=float)
        mask = np.where(np.isnan(surge), False, surge > self.SURGE_MAX)
        p = np.where(mask, self.NEUTRAL, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
