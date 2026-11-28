"""Trend-alignment filter on a shallow LightGBM champion (strong setting: SMA50 and SMA10-vs-50 must both agree)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "trend_filter_strong"
    version = "v1"
    retrain_every = 21

    BUY_UP = 0.58
    SELL_UP = 0.42
    TREND_BAND = 0.0         # any counter-trend close[t-1] vs SMA50[t] triggers a stand-aside
    USE_SECOND_TREND = True  # also stand aside when SMA10 disagrees with SMA50 in the signal direction
    VOL_WINDOW = 60
    VOL_Q = 0.80
    MIN_VOL_HIST = 30

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._hist = {}

    @staticmethod
    def _date_ints(values) -> np.ndarray:
        return pd.to_datetime(pd.Series(values)).values.astype("datetime64[ns]").astype("int64")

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True

        # volatility history per symbol for the trailing stand-aside rule;
        # only dates strictly before a prediction date are ever read.
        h = pd.DataFrame({
            "d": self._date_ints(data["date"].values),
            "s": data["symbol"].values,
            "v": data["vol_20"].to_numpy(dtype=float),
        }).dropna(subset=["v"])
        self._hist = {}
        for sym, g in h.groupby("s", sort=False):
            g = g.sort_values("d")
            self._hist[sym] = (g["d"].to_numpy(dtype="int64"), g["v"].to_numpy(dtype=float))
        return self

    def _vol_stand_aside(self, rows: pd.DataFrame, dates: np.ndarray) -> np.ndarray:
        out = np.zeros(len(rows), dtype=bool)
        vols = rows["vol_20"].to_numpy(dtype=float)
        syms = rows["symbol"].values
        for i in range(len(rows)):
            v = vols[i]
            sym = syms[i]
            if np.isnan(v) or sym not in self._hist:
                continue
            hd, hv = self._hist[sym]
            idx = np.searchsorted(hd, dates[i], side="left")
            window = hv[max(0, idx - self.VOL_WINDOW):idx]
            if len(window) < self.MIN_VOL_HIST:
                continue
            if v > np.quantile(window, self.VOL_Q):
                out[i] = True
        return out

    def _trend_counter(self, rows: pd.DataFrame):
        # close[t-1] / SMA50[t] - 1 = (1 + gap_sma50[t]) / (1 + ret_1[t]) - 1
        g = rows["gap_sma50"].to_numpy(dtype=float)
        r = rows["ret_1"].to_numpy(dtype=float)
        m = (1.0 + g) / (1.0 + r) - 1.0
        counter_call = m < -self.TREND_BAND
        counter_put = m > self.TREND_BAND
        if self.USE_SECOND_TREND:
            s = rows["sma10_vs_50"].to_numpy(dtype=float)
            counter_call = counter_call | (s < 0)
            counter_put = counter_put | (s > 0)
        return counter_call, counter_put

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        dates = self._date_ints(rows["date"].values)
        stand = self._vol_stand_aside(rows, dates)
        cc, cp = self._trend_counter(rows)
        sig_call = p >= self.BUY_UP
        sig_put = p <= self.SELL_UP
        flat = stand | (sig_call & cc) | (sig_put & cp)
        p = np.where(flat, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
