from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "dual_gbdt_agree_strong"
    version = "v1"
    retrain_every = 21
    hi = 0.56   # stronger filter: both models must be at or above this to call "up"
    lo = 0.44   # stronger filter: both models must be at or below this to call "down"
    seed = 7

    def __init__(self):
        self.lgb = None
        self.hgb = None

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        self.lgb = None
        self.hgb = None
        if len(train) < 500 or train["y"].nunique() < 2:
            return self
        X = train[FEATURES].to_numpy(dtype=float)
        y = train["y"].astype(int).to_numpy()
        self.lgb = LGBMClassifier(
            max_depth=3, min_child_samples=50, learning_rate=0.03, n_estimators=80,
            colsample_bytree=0.8, subsample=1.0, random_state=self.seed, n_jobs=1,
            deterministic=True, force_row_wise=True, verbose=-1,
        )
        self.lgb.fit(X, y)
        self.hgb = HistGradientBoostingClassifier(
            max_depth=3, min_samples_leaf=50, learning_rate=0.03, max_iter=80,
            l2_regularization=5.0, early_stopping=False, random_state=self.seed,
        )
        self.hgb.fit(X, y)
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        if self.lgb is None or self.hgb is None:
            return np.full(n, 0.5, dtype=float)
        X = rows[FEATURES].to_numpy(dtype=float)
        p1 = self.lgb.predict_proba(X)[:, 1]
        p2 = self.hgb.predict_proba(X)[:, 1]
        avg = (p1 + p2) / 2.0
        up = (p1 >= self.hi) & (p2 >= self.hi)
        down = (p1 <= self.lo) & (p2 <= self.lo)
        out = np.full(n, 0.5, dtype=float)
        mask = up | down
        out[mask] = avg[mask]
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
