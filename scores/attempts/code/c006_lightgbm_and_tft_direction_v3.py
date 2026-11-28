"""Challenger: LightGBM + MLP directional-agreement filter (strong filtering, thresholds 0.57/0.43)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "lgb_mlp_agree_strong"
    version = "v1"
    retrain_every = 21
    HI = 0.57  # agreement gate; LO = 1 - HI

    def __init__(self):
        self.lgb = None
        self.mlp = None
        self.med = None
        self.mu = None
        self.sd = None
        self.hi = self.HI
        self.lo = 1.0 - self.HI
        self.fitted = False

    def _scale(self, X):
        X = np.asarray(X, dtype=float)
        X = np.where(np.isnan(X), self.med, X)
        return (X - self.mu) / self.sd

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        from lightgbm import LGBMClassifier
        from sklearn.neural_network import MLPClassifier

        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")

        X = train[FEATURES].to_numpy(dtype=float)
        y = train["y"].astype(int).to_numpy()

        med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(med), 0.0, med)
        Xf = np.where(np.isnan(X), self.med, X)
        self.mu = Xf.mean(axis=0)
        sd = Xf.std(axis=0)
        self.sd = np.where(sd < 1e-12, 1.0, sd)

        self.lgb = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.lgb.fit(train[FEATURES], y)

        self.mlp = MLPClassifier(
            hidden_layer_sizes=(16,), alpha=1e-3, learning_rate_init=1e-3,
            batch_size=256, max_iter=40, random_state=7,
        )
        self.mlp.fit((Xf - self.mu) / self.sd, y)

        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise ValueError("model not fitted")
        p1 = self.lgb.predict_proba(rows[FEATURES])[:, 1]
        p2 = self.mlp.predict_proba(self._scale(rows[FEATURES].to_numpy(dtype=float)))[:, 1]
        both_up = (p1 >= self.hi) & (p2 >= self.hi)
        both_dn = (p1 <= self.lo) & (p2 <= self.lo)
        avg = 0.5 * (p1 + p2)
        out = np.where(both_up | both_dn, avg, 0.5)
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
