"""Challenger: champion v12 + 92/8 LightGBM/LogReg blend + two continuous vol-regime features.

Variant A (as specified): both models see FEATURES + vrp_spread (VIX - 20d annualised realised vol, in vol points)
and vix_term_ratio (VIX / VIX3M, 1.0 if missing). LogReg C=1.0. Blend 0.92 LGB / 0.08 LR.
All v12 filters (trailing-vol stand-aside with 60d recovery, crash-search skip, SPY skip) unchanged.
Risk 2.15% per trade."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.0215, 'max_open_positions': 6}
    name = "blend92_vrp_term_a"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    PCT_Q_RECOVER = 0.82
    RET_WINDOW = 60
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0

    W_LGB = 0.92
    LR_C = 1.0
    LGB_EXTRA = True
    LR_EXTRA = True

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.lr = LogisticRegression(C=self.LR_C, max_iter=500, solver="lbfgs")
        self.scaler = StandardScaler()
        self.medians = None
        self.rv_scale = float(np.sqrt(252.0))
        self.fitted = False
        self.vol_hist = {}

    # ---------- features ----------
    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[FEATURES].astype(float).copy()
        n = len(df)
        if "mk_vix" in df:
            vix = df["mk_vix"].astype(float).values
        else:
            vix = np.full(n, np.nan)
        rv = df["vol_20"].astype(float).values * self.rv_scale * 100.0
        X["vrp_spread"] = vix - rv
        if "mk_vix_term" in df:
            term = df["mk_vix_term"].astype(float).values
        else:
            term = np.full(n, np.nan)
        term = np.where(np.isfinite(term), term, 1.0)
        X["vix_term_ratio"] = term
        return X

    def _lgb_cols(self):
        return FEATURES + (["vrp_spread", "vix_term_ratio"] if self.LGB_EXTRA else [])

    def _lr_cols(self):
        return FEATURES + (["vrp_spread", "vix_term_ratio"] if self.LR_EXTRA else [])

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        med = float(np.nanmedian(train["vol_20"].astype(float).values))
        if not np.isfinite(med) or med < 0.08:
            self.rv_scale = float(np.sqrt(252.0))   # daily std -> annualised
        elif med > 3.0:
            self.rv_scale = 0.01                    # already in percent
        else:
            self.rv_scale = 1.0                     # already annualised fraction
        X = self._features(train)
        y = train["y"].astype(int).values
        self.clf.fit(X[self._lgb_cols()], y)
        Xl = X[self._lr_cols()].replace([np.inf, -np.inf], np.nan)
        self.medians = Xl.median().fillna(0.0)
        Xl = Xl.fillna(self.medians)
        self.scaler.fit(Xl.values)
        Z = np.clip(self.scaler.transform(Xl.values), -5, 5)
        self.lr.fit(Z, y)
        self.fitted = True
        self._build_vol(data)
        return self

    # ---------- v12 filters ----------
    def _build_vol(self, data: pd.DataFrame) -> None:
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = (
                g["ret_1"].astype(float)
                .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
                .std()
            )
            close = g["close"].astype(float).values
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values, close)

    def _recovering(self, close, idx) -> bool:
        j = idx - 1 - self.RET_WINDOW
        if j < 0:
            return False
        c1, c0 = close[idx - 1], close[j]
        if np.isnan(c1) or np.isnan(c0) or c0 <= 0:
            return False
        return bool(c1 / c0 - 1.0 > 0.0)

    def _stand_aside(self, sym, date) -> bool:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v, close = hist
        idx = int(np.searchsorted(d, date, side="left"))
        if idx < self.MIN_HIST:
            return False
        cur = v[idx - 1]
        window = v[max(0, idx - self.PCT_WINDOW):idx]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < self.MIN_HIST:
            return False
        q = self.PCT_Q_RECOVER if self._recovering(close, idx) else self.PCT_Q
        thr = float(np.quantile(window, q))
        return bool(cur > thr)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = self._features(rows)
        p_lgb = self.clf.predict_proba(X[self._lgb_cols()])[:, 1].astype(float)
        Xl = X[self._lr_cols()].replace([np.inf, -np.inf], np.nan).fillna(self.medians)
        Z = np.clip(self.scaler.transform(Xl.values), -5, 5)
        p_lr = self.lr.predict_proba(Z)[:, 1].astype(float)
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
