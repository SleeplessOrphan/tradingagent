"""Champion LightGBM model with a low-liquidity / high-volatility stand-aside filter (strong setting).

Note: the data table has no raw volume column, so vol_ratio is used as the volume-activity proxy.
Percentiles are trailing 252-day ranks computed only from rows dated on or before the predicted row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

_WINDOW = 252
_MIN_HIST = 60
_NEUTRAL = 0.5


class Challenger:
    name = "lowvol_standaside_strong"
    version = "v1"
    retrain_every = 21

    VOL_LOW_Q = 0.30   # stand aside when volume-activity percentile is below this
    VOL_HIGH_Q = 0.70  # stand aside when volatility percentile is above this

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
        )
        self.fitted = False
        self._hist = {}

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        self._build_history(data)
        return self

    def _build_history(self, data):
        sub = data[["date", "symbol", "vol_20", "vol_ratio"]].copy()
        sub["_d"] = pd.to_datetime(sub["date"]).astype("datetime64[ns]").values.astype("int64")
        sub = sub.sort_values(["symbol", "_d"], kind="mergesort")
        hist = {}
        for sym, g in sub.groupby("symbol", sort=False):
            hist[sym] = (
                g["_d"].to_numpy(np.int64),
                g["vol_20"].to_numpy(float),
                g["vol_ratio"].to_numpy(float),
            )
        self._hist = hist

    @staticmethod
    def _pctile(h, d, col, cur):
        if np.isnan(cur):
            return np.nan
        dates = h[0]
        idx = int(np.searchsorted(dates, d, side="right"))
        if idx == 0:
            return np.nan
        w = h[col][max(0, idx - _WINDOW):idx]
        w = w[~np.isnan(w)]
        if len(w) < _MIN_HIST:
            return np.nan
        return float(np.mean(w <= cur))

    def _stand_aside(self, rows):
        dser = pd.to_datetime(rows["date"]).astype("datetime64[ns]").values.astype("int64")
        vol20 = rows["vol_20"].to_numpy(float)
        vratio = rows["vol_ratio"].to_numpy(float)
        syms = rows["symbol"].to_numpy()
        out = np.zeros(len(rows), dtype=bool)
        for i in range(len(rows)):
            h = self._hist.get(syms[i])
            if h is None:
                continue
            pv = self._pctile(h, dser[i], 2, vratio[i])  # volume-activity proxy
            pr = self._pctile(h, dser[i], 1, vol20[i])   # volatility
            low_volume = (not np.isnan(pv)) and pv < self.VOL_LOW_Q
            high_vol = (not np.isnan(pr)) and pr > self.VOL_HIGH_Q
            out[i] = low_volume or high_vol
        return out

    def predict_proba(self, rows):
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        mask = self._stand_aside(rows)
        p = np.where(mask, _NEUTRAL, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(x)) for s, d, x in zip(rows["symbol"], rows["date"], p)]
