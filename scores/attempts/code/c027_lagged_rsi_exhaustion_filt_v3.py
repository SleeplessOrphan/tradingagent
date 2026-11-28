from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "rsi_exhaust_strong"
    version = "v1"
    retrain_every = 21

    RSI_HI = 65.0
    RSI_LO = 35.0
    LONG_T = 0.58
    SHORT_T = 0.42

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=100, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self._hist = {}
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))

        # per-symbol history of the RSI feature, sorted by date.
        # Lookups only ever use dates strictly before the row being predicted.
        sym = data["symbol"].values
        ts = pd.to_datetime(data["date"]).values.astype("int64")
        rsi = data["rsi_14"].values.astype(float)
        hist = {}
        for s in np.unique(sym):
            m = sym == s
            order = np.argsort(ts[m], kind="stable")
            hist[s] = (ts[m][order], rsi[m][order])
        self._hist = hist
        self.fitted = True
        return self

    def _lagged_rsi(self, rows: pd.DataFrame) -> np.ndarray:
        dates = pd.to_datetime(rows["date"]).values.astype("int64")
        syms = rows["symbol"].values
        out = np.full(len(rows), np.nan)
        for i, (s, t) in enumerate(zip(syms, dates)):
            h = self._hist.get(s)
            if h is None:
                continue
            hd, hr = h
            k = int(np.searchsorted(hd, t, side="left")) - 1
            if k >= 0:
                out[i] = hr[k]
        return out

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        lag = self._lagged_rsi(rows)
        overbought = (p >= self.LONG_T) & (lag > self.RSI_HI)
        oversold = (p <= self.SHORT_T) & (lag < self.RSI_LO)
        p = np.where(overbought | oversold, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
