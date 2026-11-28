"""ADX-style trend filter on LightGBM.

Stand-aside rule: where trend strength over the 14 sessions ending the day before is weak,
P(up) is reset to 0.5 so no spread is taken. Otherwise the LightGBM probability is kept.

The data table has no OHLC columns, so the 14-period ADX cannot be computed exactly. This
variant uses the Kaufman efficiency ratio on lagged daily returns as the trend-strength proxy:
|sum of returns| / sum of |daily returns| over the last 14 sessions, ending at t-1. It
measures directional persistence in the same way ADX does. Threshold: 0.25 (strongest filter).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "adx_stand_aside_strong"
    version = "v1"
    retrain_every = 21

    er_min = 0.25        # trend-strength threshold (proxy for ADX 20)
    window = 14          # lookback in sessions
    neutral = 0.5        # probability used when standing aside

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
        )
        self.fitted = False
        self._hist = {}

    def _build_history(self, data: pd.DataFrame) -> None:
        d = data[["date", "symbol", "ret_1"]].copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values(["symbol", "date"])
        self._hist = {}
        for sym, g in d.groupby("symbol", sort=False):
            self._hist[sym] = (g["date"].to_numpy(), g["ret_1"].to_numpy(dtype=float))

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        self._build_history(data)
        return self

    def _efficiency(self, sym, t) -> float:
        h = self._hist.get(sym)
        if h is None:
            return np.nan
        dates, rets = h
        k = int(np.searchsorted(dates, pd.Timestamp(t).to_datetime64(), side="left"))
        if k < self.window:
            return np.nan
        r = rets[k - self.window:k]          # strictly before t: lag 1
        if not np.all(np.isfinite(r)):
            return np.nan
        path = float(np.sum(np.abs(r)))
        if path <= 0.0:
            return 0.0
        net = float(np.prod(1.0 + r) - 1.0)
        return abs(net) / path

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        out = p.copy()
        for i, (s, t) in enumerate(zip(rows["symbol"].to_numpy(), rows["date"].to_numpy())):
            er = self._efficiency(s, t)
            if not np.isfinite(er) or er < self.er_min:
                out[i] = self.neutral
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
