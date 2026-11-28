"""Challenger C: conservative LightGBM, strong regularisation (stumps-like, heavy leaf support, feature subsampling)."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "conservative_lgbm_c"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.seed = 7
        self.clf = LGBMClassifier(
            objective="binary",
            max_depth=2,
            num_leaves=4,
            min_child_samples=250,
            reg_lambda=30.0,
            reg_alpha=2.0,
            learning_rate=0.02,
            n_estimators=100,
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.6,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )
        self.prior = 0.5
        self.fitted = False

    def fit(self, data, as_of=None):
        train = data[data["y"].notna()]
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) == 0:
            self.prior = 0.5
            self.fitted = False
            return self
        self.prior = float(train["y"].astype(float).mean())
        if train["y"].nunique() < 2 or len(train) < 500:
            self.fitted = False
            return self
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows):
        n = len(rows)
        if not self.fitted:
            return np.full(n, self.prior, dtype=float)
        p = self.clf.predict_proba(rows[FEATURES])[:, 1]
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
