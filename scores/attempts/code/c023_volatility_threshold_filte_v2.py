"""Challenger: LogReg with a trailing NATR-vs-median volatility filter (mid: K=1.0, as specified)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    name = "natr_filter_mid"
    version = "v1"
    retrain_every = 21

    K = 1.0              # override when NATR_prev < K * rolling median (medium filter, per spec)
    NATR_WINDOW = 14
    MED_WINDOW = 60

    def __init__(self):
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=1.0, max_iter=1000, random_state=7)
        self.fill = None
        self.flags = None

    def _build_flags(self, data: pd.DataFrame) -> pd.DataFrame:
        d = data[["date", "symbol", "ret_1"]].sort_values(["symbol", "date"], kind="mergesort")
        out = []
        for sym, g in d.groupby("symbol", sort=False):
            r = g["ret_1"].astype(float).abs()
            # ATR-like proxy: trailing 14-day mean absolute move (point-in-time, uses only past/current closes)
            natr = r.rolling(self.NATR_WINDOW, min_periods=self.NATR_WINDOW).mean()
            med = natr.rolling(self.MED_WINDOW, min_periods=self.MED_WINDOW).median()
            # strictly lagged by one day: NATR[t-1] < RollingMedian60(NATR)[t-1]
            prev = natr.shift(1)
            prev_med = med.shift(1)
            flag = (prev < self.K * prev_med).fillna(False).to_numpy(dtype=bool)
            out.append(pd.DataFrame({
                "date": g["date"].to_numpy(),
                "symbol": sym,
                "flag": flag,
            }))
        flags = pd.concat(out, ignore_index=True)
        return flags.drop_duplicates(["date", "symbol"], keep="last")

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")

        self.fill = train[FEATURES].astype(float).mean()
        X = train[FEATURES].astype(float).fillna(self.fill)
        self.scaler.fit(X)
        self.clf.fit(self.scaler.transform(X), train["y"].astype(int))

        self.flags = self._build_flags(data)
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows[FEATURES].astype(float).fillna(self.fill)
        p = self.clf.predict_proba(self.scaler.transform(X))[:, 1]

        key = rows[["date", "symbol"]].reset_index(drop=True)
        m = key.merge(self.flags, on=["date", "symbol"], how="left")
        filt = m["flag"].fillna(False).to_numpy(dtype=bool)
        p = np.where(filt, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
