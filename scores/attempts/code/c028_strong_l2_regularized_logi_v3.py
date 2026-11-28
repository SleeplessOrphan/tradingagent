"""Challenger: L2 logistic regression, strong shrinkage (C=0.005)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    name = "logreg_l2_strong"
    version = "v1"
    retrain_every = 21
    C = 0.005

    def __init__(self):
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            penalty="l2", C=self.C, solver="lbfgs", max_iter=1000, random_state=7
        )
        self.fitted = False

    def _transform(self, rows: pd.DataFrame) -> np.ndarray:
        x = self.scaler.transform(rows[FEATURES].astype(float).values)
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=FEATURES)
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        x = self.scaler.fit_transform(train[FEATURES].astype(float).values)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        self.clf.fit(x, train["y"].astype(int).values)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self._transform(rows))[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
