"""Mutual-confirmation ensemble (medium): LightGBM and LogReg must agree on direction, else P(up)=0.5."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    name = "confirm_mid"
    version = "v1"
    retrain_every = 21

    SEED = 7
    MARGIN = 0.0          # minimum distance from 0.5 each model must exceed to count as a signal
    DISAGREE_MODE = "flat"  # "flat": P=0.5 when models disagree; "avg": mean of the two

    def __init__(self):
        self.lgb = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=1, verbose=-1,
        )
        self.lr = LogisticRegression(C=0.5, max_iter=1000, random_state=self.SEED)
        self.medians = None
        self.mu = None
        self.sd = None
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            self.fitted = False
            return self
        Xr = train[FEATURES].astype(float)
        self.medians = Xr.median().fillna(0.0)
        Xf = Xr.fillna(self.medians)
        self.mu = Xf.mean()
        self.sd = Xf.std().replace(0, 1.0).fillna(1.0)
        Xs = (Xf - self.mu) / self.sd
        y = train["y"].astype(int)
        self.lgb.fit(Xr, y)
        self.lr.fit(Xs.values, y.values)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        if not self.fitted:
            return np.full(n, 0.5)
        Xr = rows[FEATURES].astype(float)
        p1 = self.lgb.predict_proba(Xr)[:, 1]
        Xs = (Xr.fillna(self.medians) - self.mu) / self.sd
        p2 = self.lr.predict_proba(Xs.values)[:, 1]

        d1 = p1 - 0.5
        d2 = p2 - 0.5
        agree = d1 * d2 > 0
        strong = np.minimum(np.abs(d1), np.abs(d2)) >= self.MARGIN
        up = agree & (d1 > 0) & strong
        dn = agree & (d1 < 0) & strong

        out = np.full(n, 0.5)
        out[up] = np.minimum(p1, p2)[up]
        out[dn] = np.maximum(p1, p2)[dn]
        if self.DISAGREE_MODE == "avg":
            dis = ~(up | dn)
            out[dis] = ((p1 + p2) / 2.0)[dis]
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
