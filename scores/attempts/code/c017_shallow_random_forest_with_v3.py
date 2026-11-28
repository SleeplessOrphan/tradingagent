"""Challenger variant C: very shallow random forest, strongest filtering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "rf_shallow_c"
    version = "v1"
    retrain_every = 21

    N_ESTIMATORS = 100
    MAX_DEPTH = 2
    MIN_LEAF = 400
    MAX_FEATURES = 0.5
    SEED = 42

    def __init__(self):
        self.clf = None
        self.fill = None
        self.mean = None
        self.std = None

    def _standardise(self, X: pd.DataFrame) -> np.ndarray:
        X = X.astype(float).fillna(self.fill)
        return ((X - self.mean) / self.std).values

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) < 500 or train["y"].nunique() < 2:
            raise ValueError("not enough training data")

        X = train[FEATURES].astype(float)
        self.fill = X.median().fillna(0.0)
        X = X.fillna(self.fill)
        self.mean = X.mean()
        self.std = X.std().replace(0, 1.0).fillna(1.0)
        Z = ((X - self.mean) / self.std).values
        y = train["y"].astype(int).values

        self.clf = RandomForestClassifier(
            n_estimators=self.N_ESTIMATORS,
            max_depth=self.MAX_DEPTH,
            min_samples_leaf=self.MIN_LEAF,
            max_features=self.MAX_FEATURES,
            random_state=self.SEED,
            n_jobs=1,
        )
        self.clf.fit(Z, y)
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if self.clf is None:
            return np.full(len(rows), 0.5)
        Z = self._standardise(rows[FEATURES])
        return self.clf.predict_proba(Z)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
