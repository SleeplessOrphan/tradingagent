"""Challenger: champion v11 (LightGBM + trailing-vol stand-aside, OTM single calls, SPY exclusion,
crash-search call skip) with a 90/10 LightGBM / logistic-regression probability blend.
This is the stronger setting: 2.4% per trade, capped at 6 open positions (about 14.4% of equity at risk)
and at 3 new trades per day so that entries are spread out over time."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35,
                'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02,
                'risk_per_trade_pct': 0.024, 'max_open_positions': 6,
                'max_new_trades_per_day': 3}
    name = "blend90_lr_risk24_pos6_new3"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0
    W_LGB = 0.90
    LR_C = 0.1

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.lr = LogisticRegression(C=self.LR_C, penalty="l2", solver="lbfgs", max_iter=500)
        self.scaler = StandardScaler()
        self.medians = None
        self.fitted = False
        self.vol_hist = {}

    def _lr_matrix(self, df: pd.DataFrame) -> np.ndarray:
        X = df[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        X = X.fillna(self.medians).fillna(0.0).values
        return X

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        y = train["y"].astype(int)
        self.clf.fit(train[FEATURES], y)
        self.medians = train[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan).median()
        X = self._lr_matrix(train)
        Xs = np.clip(self.scaler.fit_transform(X), -5.0, 5.0)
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

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p_lgb = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        Xs = np.clip(self.scaler.transform(self._lr_matrix(rows)), -5.0, 5.0)
        p_lr = self.lr.predict_proba(Xs)[:, 1].astype(float)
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
