"""Champion-style forecast with a short-term volatility spike filter (strong setting).

Base model: gradient-boosted trees on the shared FEATURES (stand-in for the champion's
probabilities). Filter: if 5-day realized vol / 20-day realized vol of ret_1 exceeds
SPIKE_RATIO, the probability is set to 0.5 so the strategy stands aside.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

SPIKE_RATIO = 1.60
SHORT_WIN = 5
LONG_WIN = 20


class Challenger:
    name = "volspike_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._sym = {}

    def _build_history(self, data: pd.DataFrame) -> None:
        h = data[["date", "symbol", "ret_1"]].sort_values(["symbol", "date"])
        self._sym = {}
        for sym, g in h.groupby("symbol", sort=False):
            r = g["ret_1"].to_numpy(dtype=float)
            r2 = pd.Series(r * r)
            rv_s = np.sqrt(r2.rolling(SHORT_WIN, min_periods=SHORT_WIN).mean().to_numpy())
            rv_l = np.sqrt(r2.rolling(LONG_WIN, min_periods=LONG_WIN).mean().to_numpy())
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = rv_s / rv_l
            dts = pd.to_datetime(g["date"]).to_numpy()
            self._sym[sym] = (dts, ratio)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        self._build_history(data)
        return self

    def _ratio_for(self, rows: pd.DataFrame) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        dates = pd.to_datetime(rows["date"]).to_numpy()
        syms = rows["symbol"].to_numpy()
        for i, (s, d) in enumerate(zip(syms, dates)):
            entry = self._sym.get(s)
            if entry is None:
                continue
            dts, ratio = entry
            j = np.searchsorted(dts, d, side="right") - 1
            if j >= 0:
                out[i] = ratio[j]
        return out

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        ratio = self._ratio_for(rows)
        spike = ratio > SPIKE_RATIO
        p = np.where(spike, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
