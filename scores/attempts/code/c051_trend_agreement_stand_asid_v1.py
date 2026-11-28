import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "trend_stand_aside_weak"
    version = "v1"
    retrain_every = 21

    P_HI = 0.58
    P_LO = 0.42
    VOL_PCT_MAX = 0.90      # weaker: stand aside only in the most extreme volatility
    TREND_BAND = 0.02       # weaker: counter-trend only if close is more than 2% across SMA50
    VOL_WINDOW = 252
    VOL_MIN_HIST = 60

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._vol_hist = {}

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True

        # per-symbol volatility history; only entries dated <= a row's date are read at predict time
        self._vol_hist = {}
        hist = data[["date", "symbol", "vol_20"]].copy()
        hist["date"] = pd.to_datetime(hist["date"])
        for sym, g in hist.groupby("symbol", sort=False):
            g = g.sort_values("date")
            self._vol_hist[sym] = (
                g["date"].values.astype("datetime64[ns]"),
                g["vol_20"].values.astype(float),
            )
        return self

    def _vol_pct(self, symbol, date, cur):
        h = self._vol_hist.get(symbol)
        if h is None or not np.isfinite(cur):
            return np.nan
        dates, vols = h
        k = int(np.searchsorted(dates, np.datetime64(date, "ns"), side="right"))
        vals = vols[max(0, k - self.VOL_WINDOW):k]
        vals = vals[np.isfinite(vals)]
        if len(vals) < self.VOL_MIN_HIST:
            return np.nan
        return float(np.mean(vals <= cur))

    def predict_proba(self, rows):
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        out = p.copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        vols = rows["vol_20"].values.astype(float)
        gap50 = rows["gap_sma50"].values.astype(float)
        for i in range(len(out)):
            pct = self._vol_pct(syms[i], dates[i], vols[i])
            if np.isfinite(pct) and pct > self.VOL_PCT_MAX:
                out[i] = 0.5
                continue
            if out[i] >= self.P_HI and gap50[i] < -self.TREND_BAND:
                out[i] = 0.5
            elif out[i] <= self.P_LO and gap50[i] > self.TREND_BAND:
                out[i] = 0.5
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
