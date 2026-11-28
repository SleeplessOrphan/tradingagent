"""Challenger: c040 regularised LightGBM (strong filtering), with trailing volatility stand-aside."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


def _pct_rank_last(x):
    last = x[-1]
    hist = x[:-1]
    return float((hist <= last).mean())


class Challenger:
    name = "c040_regsub_strong"
    version = "v1"
    retrain_every = 21

    COLSAMPLE = 0.60
    SUBSAMPLE = 0.70
    REG_LAMBDA = 10.0
    STAND_ASIDE_PCT = 0.70
    VOL_WINDOW = 252
    VOL_MIN = 126

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=self.SUBSAMPLE, subsample_freq=1,
            colsample_bytree=self.COLSAMPLE, reg_lambda=self.REG_LAMBDA,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_pct = {}

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True

        # Trailing percentile of market-average volatility for each date.
        # Each value uses only that date and earlier dates (backward-looking rolling window).
        mkt = data.groupby("date")["vol_20"].mean().sort_index().dropna()
        pct = mkt.rolling(self.VOL_WINDOW, min_periods=self.VOL_MIN).apply(_pct_rank_last, raw=True)
        self.vol_pct = {pd.Timestamp(k): float(v) for k, v in pct.items() if v == v}
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = np.array(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float, copy=True)
        for i, d in enumerate(rows["date"]):
            pct = self.vol_pct.get(pd.Timestamp(d), np.nan)
            if pct == pct and pct > self.STAND_ASIDE_PCT:
                p[i] = 0.5  # stand aside in high-volatility regime
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
