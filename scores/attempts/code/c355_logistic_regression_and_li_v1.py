from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "ens_lr_lgbm_a"
    version = "v1"
    retrain_every = 21

    W_LGBM = 0.65        # blend weight on LightGBM probability
    W_LR = 0.35          # blend weight on logistic regression probability
    LR_C = 0.1           # logistic regression inverse regularisation strength
    VOL_WINDOW = 20      # realized vol window (trading days)
    PCT_WINDOW = 100     # rolling window for the volatility percentile
    PCT_Q = 0.75         # stand aside when vol is above its 75th percentile
    MIN_HIST = 50        # minimum history needed before the filter can fire

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.lr = LogisticRegression(C=self.LR_C, max_iter=1000)
        self.med = None
        self.mu = None
        self.sd = None
        self.fitted = False
        self.vol_hist = {}

    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        A = X.astype(float).values.copy()
        A = np.where(np.isnan(A), self.med, A)
        return (A - self.mu) / self.sd

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = train[FEATURES].astype(float)
        y = train["y"].astype(int)
        # LightGBM on raw features (NaN tolerant)
        self.clf.fit(X, y)
        # Logistic regression on imputed, standardised features (training stats only)
        A = X.values.copy()
        med = np.nanmedian(A, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        self.med = med
        A = np.where(np.isnan(A), self.med, A)
        self.mu = A.mean(axis=0)
        sd = A.std(axis=0)
        self.sd = np.where(sd < 1e-12, 1.0, sd)
        self.lr.fit((A - self.mu) / self.sd, y.values)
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
        # only use vol observations strictly before the row's date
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
        X = rows[FEATURES]
        p_lgb = self.clf.predict_proba(X)[:, 1].astype(float)
        p_lr = self.lr.predict_proba(self._prep(X))[:, 1].astype(float)
        p = self.W_LGBM * p_lgb + self.W_LR * p_lr
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
