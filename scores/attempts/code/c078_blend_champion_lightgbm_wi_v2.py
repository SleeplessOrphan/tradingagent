"""Blend: 0.75 LightGBM + 0.25 ridge logistic regression, with a trailing-volatility filter (medium filter)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    name = "blend_mid_filter"
    version = "v1"
    retrain_every = 21

    W_LGB = 0.75          # weight on LightGBM; LogReg gets 1 - W_LGB
    PCT_HI = 0.90         # trailing vol percentile at/above which p_up is set to 0.5
    LOOKBACK = 252        # trading days of trailing vol_20 history for the percentile
    MIN_HIST = 60         # minimum history values before the filter applies

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.lgb = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.scaler = StandardScaler()
        self.lr = LogisticRegression(C=0.1, max_iter=2000)
        self.fitted = False
        self._med = None
        self._vol_by_date = {}
        self._dates = np.array([], dtype=np.int64)
        self._win = {}

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")

        self._med = train[FEATURES].median()
        Xtr = train[FEATURES].fillna(self._med).to_numpy(dtype=float)
        y = train["y"].astype(int).to_numpy()

        self.lgb.fit(Xtr, y)
        Xs = self.scaler.fit_transform(Xtr)
        self.lr.fit(Xs, y)

        # trailing vol history: uses only feature values, filtered per prediction date at predict time
        h = data[["date", "vol_20"]].dropna()
        self._vol_by_date = {}
        for d, g in h.groupby("date"):
            key = pd.Timestamp(d).value
            self._vol_by_date[key] = g["vol_20"].to_numpy(dtype=float)
        self._dates = np.array(sorted(self._vol_by_date.keys()), dtype=np.int64)
        self._win = {}
        self.fitted = True
        return self

    def _window(self, dval: int) -> np.ndarray:
        if dval in self._win:
            return self._win[dval]
        idx = int(np.searchsorted(self._dates, dval, side="right")) - 1
        if idx < 0:
            w = np.array([], dtype=float)
        else:
            start = max(0, idx - self.LOOKBACK + 1)
            parts = [self._vol_by_date[int(k)] for k in self._dates[start:idx + 1]]
            w = np.sort(np.concatenate(parts)) if parts else np.array([], dtype=float)
        self._win[dval] = w
        return w

    def _vol_pct(self, d, v: float) -> float:
        if not np.isfinite(v):
            return np.nan
        w = self._window(pd.Timestamp(d).value)
        if w.size < self.MIN_HIST:
            return np.nan
        return float(np.searchsorted(w, v, side="right")) / float(w.size)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        Xf = rows[FEATURES].fillna(self._med).to_numpy(dtype=float)
        p_lgb = self.lgb.predict_proba(Xf)[:, 1]
        p_lr = self.lr.predict_proba(self.scaler.transform(Xf))[:, 1]
        p = self.W_LGB * p_lgb + (1.0 - self.W_LGB) * p_lr

        vol = rows["vol_20"].to_numpy(dtype=float)
        dates = pd.to_datetime(rows["date"]).to_numpy()
        for i in range(len(p)):
            pct = self._vol_pct(dates[i], vol[i])
            if np.isfinite(pct) and pct >= self.PCT_HI:
                p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
