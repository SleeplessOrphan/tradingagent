"""Challenger: LightGBM (larger) + market-relative strength (vs SPY 5d/20d) + RSI, with weaker vol stand-aside (85th pct)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50}
    name = "relstr_wide"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.85
    MIN_HIST = 50

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=120, learning_rate=0.03, max_depth=4, num_leaves=15,
            min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=2.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.cols = list(FEATURES) + ["rel_return_5d", "rel_return_20d"]
        self.spy5 = pd.Series(dtype=float)
        self.spy20 = pd.Series(dtype=float)
        self.fitted = False
        self.vol_hist = {}

    def _build_spy(self, data: pd.DataFrame) -> None:
        spy = data[data["symbol"] == "SPY"]
        if len(spy) == 0:
            self.spy5 = pd.Series(dtype=float)
            self.spy20 = pd.Series(dtype=float)
            return
        idx = pd.DatetimeIndex(pd.to_datetime(spy["date"]).values)
        s5 = pd.Series(spy["ret_5"].astype(float).values, index=idx)
        s20 = pd.Series(spy["ret_20"].astype(float).values, index=idx)
        # causal: SPY 5d/20d return at date d uses only prices up to d
        self.spy5 = s5.groupby(level=0).last()
        self.spy20 = s20.groupby(level=0).last()

    def _design(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[FEATURES].astype(float).copy()
        dates = pd.DatetimeIndex(pd.to_datetime(rows["date"]).values)
        if len(self.spy5) > 0:
            s5 = self.spy5.reindex(dates).values
            s20 = self.spy20.reindex(dates).values
        else:
            s5 = np.full(len(rows), np.nan)
            s20 = np.full(len(rows), np.nan)
        X["rel_return_5d"] = rows["ret_5"].astype(float).values - s5
        X["rel_return_20d"] = rows["ret_20"].astype(float).values - s20
        return X[self.cols]

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self._build_spy(data)
        self.clf.fit(self._design(train), train["y"].astype(int))
        self.fitted = True
        self._build_vol(data)
        return self

    def _build_vol(self, data: pd.DataFrame) -> None:
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = (
                g["ret_1"].astype(float)
                .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
                .std()
            )
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values)

    def _stand_aside(self, sym, date) -> bool:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v = hist
        idx = int(np.searchsorted(d, date, side="left"))
        if idx < self.MIN_HIST:
            return False
        cur = v[idx - 1]
        window = v[max(0, idx - self.PCT_WINDOW):idx]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < self.MIN_HIST:
            return False
        thr = float(np.quantile(window, self.PCT_Q))
        return bool(cur > thr)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(self._design(rows))[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
