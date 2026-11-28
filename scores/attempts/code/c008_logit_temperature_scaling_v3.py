"""Logistic regression with logit temperature scaling: strong shrink (T=1.8)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    name = "logit_temp_strong"
    version = "v1"
    retrain_every = 21
    TEMPERATURE = 1.8

    def __init__(self):
        self.scaler = None
        self.clf = None
        self.medians = None
        self.fitted = False

    def _clean(self, frame: pd.DataFrame) -> np.ndarray:
        X = frame[FEATURES].astype(float)
        X = X.fillna(self.medians).fillna(0.0)
        return X.values

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        self.fitted = False
        if len(train) < 500 or train["y"].nunique() < 2:
            return self
        X_raw = train[FEATURES].astype(float)
        self.medians = X_raw.median()
        X = self._clean(train)
        y = train["y"].astype(int).values
        self.scaler = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=1.0, max_iter=1000, random_state=7)
        self.clf.fit(self.scaler.transform(X), y)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        if not self.fitted:
            return np.full(n, 0.5)
        z = self.clf.decision_function(self.scaler.transform(self._clean(rows)))
        z = z / self.TEMPERATURE
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
