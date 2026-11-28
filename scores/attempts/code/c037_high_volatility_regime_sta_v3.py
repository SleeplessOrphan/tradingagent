"""Volatility stand-aside filter on a small LightGBM model (stronger filter: 1.2x trailing median)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "vol_standdown_strong"
    version = "v1"
    retrain_every = 21

    VOL_MULT = 1.2     # stand aside when current vol_20 exceeds this multiple of its trailing median
    WINDOW = 60        # trailing observations used for the median (strictly before the row's date)
    MIN_HIST = 20      # minimum history needed before the filter can fire

    def __init__(self):
        self.clf = LGBMClassifier(
            max_depth=3, num_leaves=7, min_child_samples=50, learning_rate=0.03,
            n_estimators=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.hist = None

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))

        # volatility history per symbol; only ever read for dates strictly before the row being predicted
        h = data[["date", "symbol", "vol_20"]].dropna(subset=["vol_20"]).sort_values(["symbol", "date"])
        self.hist = {
            sym: (g["date"].to_numpy(), g["vol_20"].to_numpy(dtype=float))
            for sym, g in h.groupby("symbol")
        }
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        out = p.copy()
        if self.hist is None:
            return out
        dates = rows["date"].to_numpy()
        syms = rows["symbol"].to_numpy()
        cur = rows["vol_20"].to_numpy(dtype=float)
        for i in range(len(rows)):
            if np.isnan(cur[i]):
                continue
            hh = self.hist.get(syms[i])
            if hh is None:
                continue
            hd, hv = hh
            idx = int(np.searchsorted(hd, dates[i], side="left"))  # count of history dates strictly before this row
            past = hv[max(0, idx - self.WINDOW):idx]
            if len(past) < self.MIN_HIST:
                continue
            if cur[i] > self.VOL_MULT * float(np.median(past)):
                out[i] = 0.5
        return out

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
