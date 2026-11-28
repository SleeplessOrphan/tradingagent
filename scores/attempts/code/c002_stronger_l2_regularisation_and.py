"""Logistic regression with stronger L2 regularisation and exponential recency weighting.

- StandardScaler fit strictly on the training window (labelled rows with label_date <= as_of).
- LogisticRegression with C=0.05 (L2) shrinks coefficients, so probabilities move toward the base rate.
- Sample weights decay exponentially with age in trading days (half-life 252), so the coefficients
  follow regime changes smoothly. Weights are normalised to mean 1, which keeps C at its stated
  strength instead of strengthening it implicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast

C_VALUE = 0.05
HALF_LIFE_DAYS = 252.0


class Challenger:
    name = "logreg_l2_recency"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.scaler = None
        self.clf = None
        self.medians = None
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            as_of = pd.Timestamp(as_of)
            train = train[pd.to_datetime(train["label_date"]) <= as_of]
        if len(train) < 500 or train["y"].nunique() < 2:
            raise ValueError("not enough training data")

        X = train[FEATURES].astype(float)
        self.medians = X.median()
        X = X.fillna(self.medians).fillna(0.0)
        y = train["y"].astype(int).values

        # Recency weights by trading-day index within the training window.
        dates = pd.to_datetime(train["date"]).values
        uniq = np.unique(dates)
        idx = np.searchsorted(uniq, dates)
        max_idx = idx.max()
        w = 0.5 ** ((max_idx - idx) / HALF_LIFE_DAYS)
        w = w / w.mean()

        self.scaler = StandardScaler()
        Xs = self.scaler.fit_transform(X.values)

        self.clf = LogisticRegression(
            penalty="l2", C=C_VALUE, solver="lbfgs", max_iter=2000, tol=1e-6,
        )
        self.clf.fit(Xs, y, sample_weight=w)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("model not fitted")
        X = rows[FEATURES].astype(float).fillna(self.medians).fillna(0.0)
        Xs = self.scaler.transform(X.values)
        p = self.clf.predict_proba(Xs)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
