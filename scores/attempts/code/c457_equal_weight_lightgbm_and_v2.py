"""Challenger: equal-weight LightGBM + L2 logistic regression ensemble, weaker vol filter (q=0.80), slightly tighter entry thresholds for the compressed blended probability."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 16, 'stop_loss_pct': 0.5, 'target_dte': 40, 'min_dte': 28, 'max_dte': 55, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023, 'up_threshold': 0.56, 'down_threshold': 0.44}
    name = "ens_eq_q80_thr"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20      # realized vol window (trading days)
    PCT_WINDOW = 100     # rolling window for the volatility percentile
    PCT_Q = 0.80         # weaker filter: stand aside only when vol is above its 80th percentile
    MIN_HIST = 50        # minimum history needed before the filter can fire
    BLEND_W = 0.5        # weight on LightGBM (equal weight with logistic regression)
    LR_C = 1.0           # inverse L2 strength for logistic regression

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.lr = LogisticRegression(C=self.LR_C, penalty="l2", max_iter=1000, random_state=7)
        self.fitted = False
        self.vol_hist = {}
        self.med = None
        self.mu = None
        self.sd = None

    def _scale(self, X: pd.DataFrame) -> np.ndarray:
        Z = X[FEATURES].astype(float).values
        Z = np.where(np.isnan(Z), self.med, Z)
        return (Z - self.mu) / self.sd

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = train[FEATURES].astype(float)
        y = train["y"].astype(int)
        # imputation and scaling statistics from training rows only
        self.med = X.median().fillna(0.0).values
        Zf = np.where(np.isnan(X.values), self.med, X.values)
        self.mu = Zf.mean(axis=0)
        sd = Zf.std(axis=0)
        sd[sd < 1e-12] = 1.0
        self.sd = sd
        self.clf.fit(X, y)
        self.lr.fit(self._scale(X), y)
        self.fitted = True
        self._build_vol(data)
        return self

    def _build_vol(self, data: pd.DataFrame) -> None:
        # Realized vol at date d uses only ret_1 up to d (causal rolling std).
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
        # only use vol observations strictly before the row's date (i.e. up to t-1)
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
        p_lgb = self.clf.predict_proba(rows[FEATURES].astype(float))[:, 1].astype(float)
        p_lr = self.lr.predict_proba(self._scale(rows))[:, 1].astype(float)
        p = (self.BLEND_W * p_lgb + (1.0 - self.BLEND_W) * p_lr).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
