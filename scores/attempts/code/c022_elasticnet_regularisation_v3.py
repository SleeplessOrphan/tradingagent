from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    name = "enet_logreg_strong"
    version = "v1"
    retrain_every = 21

    C = 0.03
    l1_ratio = 0.7

    def __init__(self):
        self.scaler = None
        self.clf = None
        self.medians = None
        self.const = 0.5

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        X = train[FEATURES].astype(float)
        self.medians = X.median().fillna(0.0)
        X = X.fillna(self.medians).fillna(0.0).to_numpy()
        y = train["y"].astype(int).to_numpy()
        self.const = float(y.mean()) if len(y) else 0.5
        self.scaler = StandardScaler().fit(X)
        if len(y) < 500 or len(np.unique(y)) < 2:
            self.clf = None
            return self
        self.clf = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=self.C,
            l1_ratio=self.l1_ratio,
            random_state=42,
            max_iter=1000,
            tol=1e-4,
        )
        self.clf.fit(self.scaler.transform(X), y)
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        if self.clf is None or self.scaler is None:
            return np.full(n, self.const, dtype=float)
        X = rows[FEATURES].astype(float).fillna(self.medians).fillna(0.0).to_numpy()
        p = self.clf.predict_proba(self.scaler.transform(X))[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
