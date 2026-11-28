"""L1 (sparse) logistic regression, strong filtering: C chosen on a time-ordered validation split."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from agent.model import FEATURES, Forecast

C_GRID = (0.005, 0.01, 0.02, 0.05)
DEFAULT_C = 0.01
VAL_FRACTION = 0.2
MIN_ROWS = 500
SEED = 7


class Challenger:
    name = "l1_logreg_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = None
        self.mu = None
        self.sd = None
        self.C = None
        self.fitted = False

    def _scale(self, X):
        Z = (X - self.mu) / self.sd
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

    def _make(self, C):
        return LogisticRegression(
            penalty="l1", solver="liblinear", C=C, max_iter=1000, random_state=SEED
        )

    def _select_C(self, train, X, y):
        ud = np.sort(train["date"].unique())
        cut_idx = int(len(ud) * (1.0 - VAL_FRACTION))
        if cut_idx <= 0 or cut_idx >= len(ud):
            return DEFAULT_C
        cut = ud[cut_idx]
        fit_mask = (train["label_date"] < cut).to_numpy()
        val_mask = (train["date"] >= cut).to_numpy()
        if fit_mask.sum() < MIN_ROWS or val_mask.sum() < 100:
            return DEFAULT_C
        yf, yv = y[fit_mask], y[val_mask]
        if len(np.unique(yf)) < 2 or len(np.unique(yv)) < 2:
            return DEFAULT_C
        Xf = self._scale(X[fit_mask])
        Xv = self._scale(X[val_mask])
        best_C, best_loss = DEFAULT_C, np.inf
        for C in C_GRID:
            m = self._make(C).fit(Xf, yf)
            p = np.clip(m.predict_proba(Xv)[:, 1], 1e-6, 1 - 1e-6)
            loss = log_loss(yv, p, labels=[0, 1])
            if loss < best_loss:
                best_C, best_loss = C, loss
        return best_C

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=list(FEATURES))
        train = train.sort_values(["date", "symbol"])
        if train["y"].nunique() < 2 or len(train) < MIN_ROWS:
            raise ValueError("not enough training data")

        X = train[FEATURES].to_numpy(dtype=float)
        y = train["y"].astype(int).to_numpy()

        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)

        self.C = self._select_C(train, X, y)
        self.clf = self._make(self.C).fit(self._scale(X), y)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows[FEATURES].to_numpy(dtype=float)
        p = self.clf.predict_proba(self._scale(X))[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
