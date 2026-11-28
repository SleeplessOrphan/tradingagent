"""Challenger v1: champion LightGBM + Parkinson high-low volatility features (5d/10d/20d) + squeeze ratio + vol stand-aside (75th pct)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

LN4 = 4.0 * math.log(2.0)


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50}
    name = "parkinson_squeeze_mid"
    version = "v1"
    retrain_every = 21

    PK_COLS = ["pk_vol_10d", "vol_squeeze_ratio"]
    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.pk = None

    # ---------- Parkinson volatility (causal, per symbol, uses only bars up to each date) ----------
    def _pk_frame(self, data: pd.DataFrame) -> pd.DataFrame:
        d = data[["symbol", "date", "high", "low"]].copy()
        d["date"] = pd.to_datetime(d["date"])
        hi = d["high"].astype(float).values
        lo = d["low"].astype(float).values
        with np.errstate(divide="ignore", invalid="ignore"):
            lr2 = np.log(hi / lo) ** 2
        lr2 = np.where(np.isfinite(lr2), lr2, np.nan)
        d["k"] = lr2 / LN4
        d = d.sort_values(["symbol", "date"], kind="mergesort")
        g = d.groupby("symbol", sort=False)["k"]
        d["pk5"] = np.sqrt(g.transform(lambda s: s.rolling(5, min_periods=5).mean()))
        d["pk10"] = np.sqrt(g.transform(lambda s: s.rolling(10, min_periods=10).mean()))
        d["pk20"] = np.sqrt(g.transform(lambda s: s.rolling(20, min_periods=20).mean()))
        with np.errstate(divide="ignore", invalid="ignore"):
            sq = d["pk5"].values / d["pk20"].values
        sq = np.where(np.isfinite(sq), sq, np.nan)
        d["pk_vol_10d"] = d["pk10"]
        d["vol_squeeze_ratio"] = sq
        return d[["symbol", "date", "pk_vol_10d", "vol_squeeze_ratio"]].reset_index(drop=True)

    def _design(self, rows: pd.DataFrame) -> np.ndarray:
        base = rows[FEATURES].astype(float).reset_index(drop=True).values
        key = pd.DataFrame({
            "symbol": rows["symbol"].values,
            "date": pd.to_datetime(rows["date"]).values,
        })
        m = key.merge(self.pk, on=["symbol", "date"], how="left")
        extra = m[self.PK_COLS].astype(float).values
        return np.column_stack([base, extra])

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        self.pk = self._pk_frame(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = self._design(train)
        self.clf.fit(X, train["y"].astype(int).values)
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
        X = self._design(rows)
        p = self.clf.predict_proba(X)[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
