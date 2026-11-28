"""Conservative shallow LightGBM, stronger filtering (stumps-like, high leaf minimum, strong L1/L2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "conservative_lgbm_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=50,
            learning_rate=0.03,
            max_depth=2,
            num_leaves=4,
            min_child_samples=120,
            colsample_bytree=0.6,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=1.0,
            reg_lambda=3.0,
            random_state=42,
            n_jobs=4,
            deterministic=True,
            force_col_wise=True,
            verbose=-1,
        )
        self.fitted = False
        self.const_p = 0.5

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) < 500 or train["y"].nunique() < 2:
            self.fitted = False
            self.const_p = float(train["y"].mean()) if len(train) else 0.5
            return self
        self.clf.fit(train[FEATURES].values, train["y"].astype(int).values)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        if not self.fitted:
            return np.full(n, self.const_p, dtype=float)
        p = self.clf.predict_proba(rows[FEATURES].values)[:, 1]
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
