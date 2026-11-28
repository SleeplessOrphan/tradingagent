from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "sma50_filter_strong"
    version = "v1"
    retrain_every = 21
    # Counter-trend test on gap_sma50 (close / SMA50 - 1).
    # Call side filtered when gap < BAND; put side filtered when gap > -BAND.
    BAND = 0.02
    SHRINK = 1.0  # 1.0 = set p to 0.5 on counter-trend rows

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def _base_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self._base_proba(rows)
        gap = rows["gap_sma50"].to_numpy(dtype=float)
        gap = np.where(np.isnan(gap), 0.0, gap)

        call_side = p >= 0.58
        put_side = p <= 0.42
        counter_call = call_side & (gap < self.BAND)
        counter_put = put_side & (gap > -self.BAND)
        counter = counter_call | counter_put

        p_new = p.copy()
        p_new[counter] = p[counter] - self.SHRINK * (p[counter] - 0.5)
        return np.clip(p_new, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
