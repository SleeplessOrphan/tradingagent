"""Equal-weight ensemble of logistic regression and a small LightGBM classifier (medium filtering, per planner spec)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    name = "ens_lr_lgb_mid"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.lr = LogisticRegression(C=0.2, solver="lbfgs", max_iter=500)
        self.gbm = LGBMClassifier(
            n_estimators=60, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1, deterministic=True,
        )
        self.scaler = StandardScaler()
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=FEATURES)
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = train[FEATURES].to_numpy(dtype=float)
        y = train["y"].astype(int).to_numpy()
        self.scaler.fit(X)
        self.lr.fit(self.scaler.transform(X), y)
        self.gbm.fit(X, y)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows[FEATURES].to_numpy(dtype=float)
        p_gbm = self.gbm.predict_proba(X)[:, 1]
        Xs = self.scaler.transform(X)
        Xs = np.where(np.isnan(Xs), 0.0, Xs)
        p_lr = self.lr.predict_proba(Xs)[:, 1]
        p = 0.5 * (p_lr + p_gbm)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
