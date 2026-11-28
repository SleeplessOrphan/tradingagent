"""HistGradientBoosting with trailing-volatility stand-aside (strong filter: 70th percentile)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "hgb_vol_standaside_p70"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 60
    MIN_OBS = 30
    VOL_PCT = 0.70
    STAND_P = 0.5

    def __init__(self):
        self.clf = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=2.0,
            early_stopping=False,
            random_state=42,
        )
        self.fitted = False
        self.vol_thr = np.inf
        self._hist = {}

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True

        sub = pd.DataFrame({
            "date": pd.to_datetime(data["date"]).values,
            "symbol": data["symbol"].values,
            "ret": data["ret_1"].astype(float).values,
        })
        sub = sub.sort_values(["symbol", "date"], kind="mergesort")

        if as_of is not None:
            cutoff = pd.Timestamp(as_of)
        else:
            cutoff = pd.Timestamp(pd.to_datetime(train["date"]).max())

        # threshold from training-period trailing volatilities only
        hist_train = sub[sub["date"] <= cutoff.to_datetime64()]
        vals = []
        for _, g in hist_train.groupby("symbol", sort=False):
            r = g["ret"].shift(1).rolling(self.VOL_WINDOW, min_periods=self.MIN_OBS).std()
            vals.append(r.dropna().values)
        allv = np.concatenate(vals) if vals else np.array([])
        self.vol_thr = float(np.quantile(allv, self.VOL_PCT)) if allv.size >= 50 else np.inf

        # full return history per symbol; predictions only read dates strictly before the row date
        self._hist = {}
        for sym, g in sub.groupby("symbol", sort=False):
            self._hist[sym] = (
                g["date"].values.astype("datetime64[ns]"),
                g["ret"].values.astype(float),
            )
        return self

    def _trail_vol(self, sym, date):
        h = self._hist.get(sym)
        if h is None:
            return np.nan
        dates, rets = h
        d64 = pd.Timestamp(date).to_datetime64().astype("datetime64[ns]")
        idx = int(np.searchsorted(dates, d64, side="left"))
        w = rets[max(0, idx - self.VOL_WINDOW):idx]
        w = w[~np.isnan(w)]
        if w.size < self.MIN_OBS:
            return np.nan
        return float(np.std(w, ddof=1))

    def predict_proba(self, rows):
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        stand = np.zeros(len(rows), dtype=bool)
        for i, (s, d) in enumerate(zip(rows["symbol"].values, rows["date"].values)):
            v = self._trail_vol(s, d)
            if np.isfinite(v) and v > self.vol_thr:
                stand[i] = True
        p[stand] = self.STAND_P
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
