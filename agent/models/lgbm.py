"""LightGBM forecast model: gradient-boosted trees on the same signals as the baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..model import FEATURES, Forecast


class LightGBMModel:
    key = "lightgbm"
    name = "lightgbm"
    version = "v1"
    retrain_every = 21

    def __init__(self, seed: int = 7):
        from lightgbm import LGBMClassifier

        # deliberately small and heavily regularised: daily returns are mostly noise
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=seed, n_jobs=-1, verbose=-1,
        )
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "LightGBMModel":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(rows[FEATURES])[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
