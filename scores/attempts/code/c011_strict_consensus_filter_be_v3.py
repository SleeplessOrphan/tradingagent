"""Margin consensus ensemble: LightGBM and logistic regression must both clear a margin in the same direction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "consensus_margin"
    version = "v1"
    retrain_every = 21

    # both models must sit at least this far from 0.5, on the same side, before trading
    MARGIN = 0.02

    def __init__(self):
        self.lgb = None
        self.lr = None
        self.medians = None
        self.mean = None
        self.scale = None
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        from lightgbm import LGBMClassifier
        from sklearn.linear_model import LogisticRegression

        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")

        X = train[FEATURES].astype(float)
        y = train["y"].astype(int).values

        # scaling and imputation statistics from training rows only
        self.medians = X.median().fillna(0.0)
        Xf = X.fillna(self.medians).values
        self.mean = Xf.mean(axis=0)
        sd = Xf.std(axis=0)
        self.scale = np.where(sd > 1e-12, sd, 1.0)

        self.lgb = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.lgb.fit(X, y)

        self.lr = LogisticRegression(C=1.0, max_iter=1000)
        self.lr.fit((Xf - self.mean) / self.scale, y)

        self.fitted = True
        return self

    def _raw(self, rows: pd.DataFrame):
        X = rows[FEATURES].astype(float)
        p_lgb = self.lgb.predict_proba(X)[:, 1]
        Xf = X.fillna(self.medians).values
        p_lr = self.lr.predict_proba((Xf - self.mean) / self.scale)[:, 1]
        return np.asarray(p_lgb, dtype=float), np.asarray(p_lr, dtype=float)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        a, b = self._raw(rows)
        avg = 0.5 * (a + b)
        m = self.MARGIN
        agree_up = (a > 0.5 + m) & (b > 0.5 + m)
        agree_dn = (a < 0.5 - m) & (b < 0.5 - m)
        # stronger filter: only trade when both models clear the margin on the same side
        p = np.where(agree_up | agree_dn, avg, 0.5)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
