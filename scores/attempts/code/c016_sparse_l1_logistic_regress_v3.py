"""Sparse L1 logistic regression, stronger filtering (C=0.02)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    name = "l1_logit_c02"
    version = "v1"
    retrain_every = 21

    C = 0.02
    SEED = 7

    def __init__(self):
        self.scaler = None
        self.clf = None
        self.means = None
        self.const = 0.5

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=FEATURES)
        self.clf = None
        self.scaler = None
        self.means = None
        if len(train) == 0:
            self.const = 0.5
            return self
        y = train["y"].astype(int).to_numpy()
        self.const = float(np.clip(y.mean(), 0.0, 1.0))
        if len(np.unique(y)) < 2 or len(train) < 500:
            return self
        X = train[FEATURES].to_numpy(dtype=float)
        self.means = X.mean(axis=0)
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.clf = LogisticRegression(
            penalty="l1", solver="liblinear", C=self.C,
            fit_intercept=True, random_state=self.SEED, max_iter=1000,
        )
        self.clf.fit(Xs, y)
        return self

    def predict_proba(self, rows):
        n = len(rows)
        if self.clf is None or self.scaler is None:
            return np.full(n, self.const, dtype=float)
        X = rows[FEATURES].to_numpy(dtype=float)
        X = np.where(np.isnan(X), self.means, X)
        Xs = self.scaler.transform(X)
        p = self.clf.predict_proba(Xs)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
