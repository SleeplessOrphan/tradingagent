"""Challenger: champion with a 70/30 LightGBM / logistic-regression blend, but thresholds loosened slightly
(0.565 / 0.435) because blending with a near-0.5 logistic model compresses the probability spread.
Setting B: spec blend plus compensation for the compressed spread."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023, 'up_threshold': 0.565, 'down_threshold': 0.435}
    name = "lgbm_logreg_blend_loose_thr"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0
    W_LGBM = 0.70
    LR_C = 0.1

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.scaler = StandardScaler()
        self.lr = LogisticRegression(C=self.LR_C, max_iter=500, random_state=7)
        self.medians = None
        self.fitted = False
        self.vol_hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        y = train["y"].astype(int)
        self.clf.fit(train[FEATURES], y)
        X = train[FEATURES].astype(float)
        self.medians = X.median().fillna(0.0)
        Xf = np.nan_to_num(X.fillna(self.medians).values, nan=0.0, posinf=0.0, neginf=0.0)
        Xs = self.scaler.fit_transform(Xf)
        self.lr.fit(Xs, y)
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

    def _blend(self, rows: pd.DataFrame) -> np.ndarray:
        p_gb = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        X = rows[FEATURES].astype(float).fillna(self.medians)
        Xf = np.nan_to_num(X.values, nan=0.0, posinf=0.0, neginf=0.0)
        p_lr = self.lr.predict_proba(self.scaler.transform(Xf))[:, 1].astype(float)
        return self.W_LGBM * p_gb + (1.0 - self.W_LGBM) * p_lr

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self._blend(rows).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
