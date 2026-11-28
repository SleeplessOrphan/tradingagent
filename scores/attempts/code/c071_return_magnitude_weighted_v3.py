"""Challenger C: LightGBM with return-magnitude sample weights (strong clip, shallower and more regularised trees)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


_LO = 0.2
_HI = 8.0


def _magnitude_weights(train: pd.DataFrame, data: pd.DataFrame, lo: float, hi: float) -> np.ndarray:
    # Forward 5-day return of row (symbol, t) equals ret_5 of the row (symbol, t+5),
    # whose date is the label_date of the training row. Only label_date <= as_of is used.
    fut = data.loc[:, ["symbol", "date", "ret_5"]].drop_duplicates(["symbol", "date"])
    fut = fut.rename(columns={"date": "label_date", "ret_5": "fwd_ret5"})
    m = train[["symbol", "label_date", "vol_20"]].merge(fut, on=["symbol", "label_date"], how="left")
    fwd = m["fwd_ret5"].to_numpy(dtype=float)
    vol = m["vol_20"].to_numpy(dtype=float)
    mag = np.abs(fwd) / (vol + 1e-6)
    mag = np.where(np.isfinite(mag), mag, np.nan)
    w = np.clip(mag, lo, hi)
    w = np.where(np.isfinite(w), w, 1.0)
    w = w / w.mean()
    return w


class Challenger:
    name = "mag_weighted_lgbm_c"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = None
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        from lightgbm import LGBMClassifier

        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")

        w = _magnitude_weights(train, data, _LO, _HI)
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=400, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=10.0, random_state=7, n_jobs=4, verbose=-1,
        )
        self.clf.fit(train[FEATURES], train["y"].astype(int), sample_weight=w)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(rows[FEATURES])[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
