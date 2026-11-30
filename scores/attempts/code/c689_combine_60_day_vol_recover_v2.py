"""Challenger: champion v11 (LightGBM + trailing-vol stand-aside, OTM single calls, crash-search call skip)
plus (1) a 60-day vol-recovery relaxation of the stand-aside filter, (2) a 90/10 blend of LightGBM with a
standard-scaled L2 logistic regression (C=0.1), (3) 2.35% risk per trade and 6 open positions.

Variant B (medium, 60-day window): once 20-day vol is at most 85% of its 60-day peak and lower than 5 days
ago, the stand-aside percentile is computed over the last 60 days only (so the crash peak drops out quickly
as reference shifts) at the 80th percentile."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35,
                'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02,
                'risk_per_trade_pct': 0.0235, 'max_open_positions': 6}
    name = "volrecov_lgblr_b"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    PEAK_WINDOW = 60
    RECOVER_FRAC = 0.85
    DECLINE_LAG = 5
    RELAX_Q = 0.80
    RELAX_WINDOW = 60
    W_LGB = 0.90
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.lr = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=0.1, penalty="l2", max_iter=1000, solver="lbfgs")),
        ])
        self.fitted = False
        self.vol_hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = train[FEATURES].astype(float)
        y = train["y"].astype(int)
        self.clf.fit(X, y)
        self.lr.fit(X.replace([np.inf, -np.inf], np.nan), y)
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
        if np.isnan(cur):
            return False
        q, win_len, min_n = self.PCT_Q, self.PCT_WINDOW, self.MIN_HIST
        peak_win = v[max(0, idx - self.PEAK_WINDOW):idx]
        peak_win = peak_win[~np.isnan(peak_win)]
        if len(peak_win) > 0 and idx - 1 - self.DECLINE_LAG >= 0:
            peak = float(np.max(peak_win))
            prev = v[idx - 1 - self.DECLINE_LAG]
            if peak > 0 and cur <= self.RECOVER_FRAC * peak and not np.isnan(prev) and cur < prev:
                q, win_len, min_n = self.RELAX_Q, self.RELAX_WINDOW, 40
        window = v[max(0, idx - win_len):idx]
        window = window[~np.isnan(window)]
        if len(window) < min_n:
            return False
        thr = float(np.quantile(window, q))
        return bool(cur > thr)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows[FEATURES].astype(float)
        p_lgb = self.clf.predict_proba(X)[:, 1].astype(float)
        p_lr = self.lr.predict_proba(X.replace([np.inf, -np.inf], np.nan))[:, 1].astype(float)
        p = (self.W_LGB * p_lgb + (1.0 - self.W_LGB) * p_lr).copy()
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
