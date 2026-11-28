"""Champion LightGBM with out-of-fold Platt scaling (strong calibration, C=0.01, 8 folds)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from agent.model import FEATURES, Forecast

_SEED = 7
_N_FOLDS = 8
_PLATT_C = 0.01


class Challenger:
    name = "platt_lgbm_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.params = dict(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=_SEED, n_jobs=1, verbose=-1, deterministic=True,
        )
        self.clf = None
        self.calib = None
        self.fitted = False

    def _make(self):
        return LGBMClassifier(**self.params)

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = train[FEATURES].to_numpy(dtype=float)
        y = train["y"].astype(int).to_numpy()

        # out-of-fold raw margins for Platt calibration
        oof = np.zeros(len(y))
        kf = KFold(n_splits=_N_FOLDS, shuffle=False)
        for tr_idx, va_idx in kf.split(X):
            m = self._make().fit(X[tr_idx], y[tr_idx])
            oof[va_idx] = m.predict(X[va_idx], raw_score=True)

        self.calib = LogisticRegression(C=_PLATT_C, solver="lbfgs").fit(oof.reshape(-1, 1), y)
        self.clf = self._make().fit(X, y)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows[FEATURES].to_numpy(dtype=float)
        margin = self.clf.predict(X, raw_score=True).reshape(-1, 1)
        return self.calib.predict_proba(margin)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
