"""Platt-calibrated LightGBM, strong filtering: heavily regularised leaves and probabilities shrunk toward 0.5."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV

from agent.model import FEATURES, Forecast


class Challenger:
    name = "platt_lgb_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.base_params = dict(
            n_estimators=100, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1, deterministic=True,
        )
        self.shrink = 0.5  # pulls calibrated probabilities toward 0.5 so only strong conviction trades
        self.model = None
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        base = LGBMClassifier(**self.base_params)
        self.model = CalibratedClassifierCV(base, method="sigmoid", cv=5)
        self.model.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.model.predict_proba(rows[FEATURES])[:, 1]
        p = 0.5 + self.shrink * (p - 0.5)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
