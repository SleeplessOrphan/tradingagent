"""Challenger (strong): LightGBM + symbol vol filter + market-wide vol regime stand-aside at the 70th percentile over a shorter window."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "mkt_vol_strong"
    version = "v1"
    retrain_every = 21

    SYM_Q = 0.8          # champion symbol-level 20d vol filter: stand aside above trailing-train 80th pct
    MKT_Q = 0.7          # market-wide median vol must exceed this quantile of its trailing window
    MKT_WINDOW = 126     # shorter trailing window (trading days) for the market median
    MKT_MIN_OBS = 60
    SEED = 7

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=-1, verbose=-1,
        )
        self.sym_thr = {}
        self.mkt = None
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.sym_thr = train.groupby("symbol")["vol_20"].quantile(self.SYM_Q).to_dict()
        # cross-sectional median of vol_20 per date; predictions only read dates <= row date
        d = pd.to_datetime(data["date"])
        frame = pd.DataFrame({"d": d.to_numpy(), "v": data["vol_20"].to_numpy(dtype=float)})
        self.mkt = frame.groupby("d")["v"].median().sort_index()
        self.fitted = True
        return self

    def _market_flags(self, dates) -> dict:
        out = {}
        if self.mkt is None:
            return out
        idx = self.mkt.index
        vals = self.mkt.to_numpy(dtype=float)
        for dd in dates:
            d = pd.Timestamp(dd)
            pos = idx.searchsorted(d, side="right")  # number of index entries <= d
            if pos == 0 or idx[pos - 1] != d:
                out[d] = False
                continue
            cur = vals[pos - 1]
            hist = vals[max(0, pos - self.MKT_WINDOW):pos]
            hist = hist[~np.isnan(hist)]
            if np.isnan(cur) or len(hist) < self.MKT_MIN_OBS:
                out[d] = False
                continue
            out[d] = bool(cur > np.quantile(hist, self.MKT_Q))
        return out

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        dates = pd.to_datetime(rows["date"])
        flags = self._market_flags(pd.unique(dates))
        mkt_hi = np.array([flags.get(pd.Timestamp(x), False) for x in dates], dtype=bool)
        thr = rows["symbol"].map(self.sym_thr).astype(float).to_numpy()
        sym_hi = rows["vol_20"].to_numpy(dtype=float) > thr
        stand = mkt_hi | sym_hi
        p = np.where(stand, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
