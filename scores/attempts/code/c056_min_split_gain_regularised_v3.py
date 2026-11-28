from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "msg_strong"
    version = "v1"
    retrain_every = 21

    # stronger filtering: large min_split_gain, fewer leaves, larger leaf size
    _params = dict(
        n_estimators=300, learning_rate=0.03, num_leaves=5, max_depth=3,
        min_child_samples=60, min_split_gain=0.06, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
    )
    _vol_window = 60
    _vol_pct = 0.8
    _min_window = 20

    def __init__(self):
        self.clf = LGBMClassifier(**self._params)
        self.fitted = False
        self._vol_hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        d = data.copy()
        d["date"] = pd.to_datetime(d["date"])

        # per-symbol volatility history; only used at predict time, filtered by row date
        self._vol_hist = {}
        vd = d.dropna(subset=["vol_20"]).sort_values("date")
        for sym, g in vd.groupby("symbol", sort=False):
            self._vol_hist[sym] = (g["date"].values, g["vol_20"].values.astype(float))

        train = d.dropna(subset=["y"])
        if as_of is not None:
            train = train[pd.to_datetime(train["label_date"]) <= pd.to_datetime(as_of)]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def _stand_aside(self, rows: pd.DataFrame) -> np.ndarray:
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        vols = rows["vol_20"].values.astype(float)
        out = np.zeros(len(rows), dtype=bool)
        for i in range(len(rows)):
            h = self._vol_hist.get(syms[i])
            if h is None or np.isnan(vols[i]):
                continue
            hd, hv = h
            k = np.searchsorted(hd, dates[i], side="right")  # only history up to this row's date
            win = hv[max(0, k - self._vol_window):k]
            if len(win) < self._min_window:
                continue
            rank = float(np.mean(win <= vols[i]))
            out[i] = rank > self._vol_pct
        return out

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float)
        stand = self._stand_aside(rows)
        p = np.where(stand, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
