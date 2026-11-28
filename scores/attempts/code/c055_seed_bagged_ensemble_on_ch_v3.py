"""Seed-bagged LightGBM ensemble with stand-aside at 70th pct and probability shrinkage (stronger filter)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "seed_bag_vol70_shrink"
    version = "v1"
    retrain_every = 21

    SEEDS = [42, 101, 202, 303, 404]
    VOL_PCT = 70.0
    SHRINK = 0.75

    def __init__(self):
        self.models = []
        self.vol_threshold = np.inf
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")

        X = train[FEATURES]
        y = train["y"].astype(int)

        self.models = []
        for seed in self.SEEDS:
            clf = LGBMClassifier(
                n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=3,
                min_child_samples=200, subsample=0.85, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=5.0, random_state=seed,
                n_jobs=4, verbose=-1, deterministic=True, force_row_wise=True,
            )
            clf.fit(X, y)
            self.models.append(clf)

        vol = train["vol_20"].astype(float).dropna()
        self.vol_threshold = float(np.percentile(vol, self.VOL_PCT)) if len(vol) else np.inf
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows[FEATURES]
        preds = np.array([m.predict_proba(X)[:, 1] for m in self.models])
        p = preds.mean(axis=0)
        p = 0.5 + self.SHRINK * (p - 0.5)
        vol = rows["vol_20"].astype(float).to_numpy()
        stand_aside = vol > self.vol_threshold  # NaN compares False, keeps model prediction
        p = np.where(stand_aside, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
