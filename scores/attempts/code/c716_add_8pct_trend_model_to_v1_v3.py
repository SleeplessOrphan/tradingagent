"""Challenger: champion v13 plus an 8% composite-trend model.

Trend score: the 10/20/60-day returns are vol-normalised and z-scored with training statistics, then averaged
with equal weights. A 1-D logistic calibration fitted on training rows turns the score into P(up). The slope is
forced to be non-negative, so the score can only act as momentum and never flips into mean reversion.
Blend: 0.85 LightGBM, 0.07 LogReg, 0.08 Trend."""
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
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "blend85_7_trend8_composite"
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

    LGB_WEIGHT = 0.85
    LR_WEIGHT = 0.07
    TREND_WEIGHT = 0.08
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1
    Z_CLIP = 5.0

    def __init__(self):
        self.clf = self._make_lgb()
        self.clf_recent = self._make_lgb()
        self.has_recent = False
        self.lr = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=self.LR_C, max_iter=500)),
        ])
        self.z_mu = np.zeros(3)
        self.z_sd = np.ones(3)
        self.t_a = 0.0
        self.t_b = 0.0
        self.has_trend = False
        self.fitted = False
        self.vol_hist = {}

    @staticmethod
    def _make_lgb():
        return LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )

    @staticmethod
    def _X(df):
        return df[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)

    def _norm(self, r10, r20, r60, vol):
        vol = np.asarray(vol, dtype=float)
        vol = np.where((vol > 0) & np.isfinite(vol), vol, np.nan)
        z10 = np.asarray(r10, float) / (vol * np.sqrt(10.0))
        z20 = np.asarray(r20, float) / (vol * np.sqrt(20.0))
        z60 = np.asarray(r60, float) / (vol * np.sqrt(60.0))
        Z = np.column_stack([z10, z20, z60])
        Z[~np.isfinite(Z)] = np.nan
        return np.clip(Z, -self.Z_CLIP, self.Z_CLIP)

    def _score(self, Z):
        S = (Z - self.z_mu) / self.z_sd
        cnt = np.sum(~np.isnan(S), axis=1)
        tot = np.nansum(S, axis=1)
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        y = train["y"].astype(int)
        X = self._X(train)
        self.clf.fit(train[FEATURES], y)
        self.lr.fit(X, y)

        close = data["close"].astype(float)
        g = close.groupby(data["symbol"])
        r10_all = close / g.shift(10) - 1.0
        r60_all = close / g.shift(60) - 1.0
        Zt = self._norm(r10_all.loc[train.index].values, train["ret_20"].astype(float).values,
                        r60_all.loc[train.index].values, train["vol_20"].astype(float).values)
        self.has_trend = False
        mu = np.nanmean(Zt, axis=0)
        sd = np.nanstd(Zt, axis=0)
        if np.all(np.isfinite(mu)) and np.all(np.isfinite(sd)):
            self.z_mu = mu
            self.z_sd = np.where(sd > 1e-9, sd, 1.0)
            s = self._score(Zt)
            ok = ~np.all(np.isnan(Zt), axis=1)
            yy = y.values[ok]
            if ok.sum() >= 500 and yy.min() != yy.max():
                cal = LogisticRegression(C=1.0, max_iter=500)
                cal.fit(s[ok].reshape(-1, 1), yy)
                self.t_a = float(cal.intercept_[0])
                self.t_b = max(0.0, float(cal.coef_[0, 0]))
                if self.t_b == 0.0:
                    base = float(np.clip(yy.mean(), 1e-4, 1 - 1e-4))
                    self.t_a = float(np.log(base / (1.0 - base)))
                self.has_trend = True

        dates = np.sort(pd.to_datetime(train["date"]).unique())
        self.has_recent = False
        if len(dates) > self.RECENT_DAYS:
            cutoff = dates[-self.RECENT_DAYS]
            rec = train[pd.to_datetime(train["date"]) >= cutoff]
            if len(rec) >= 500 and rec["y"].nunique() == 2:
                self.clf_recent = self._make_lgb()
                self.clf_recent.fit(rec[FEATURES], rec["y"].astype(int))
                self.has_recent = True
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

    def _trend_X(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        r10 = np.full(n, np.nan)
        r60 = np.full(n, np.nan)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        now = rows["close"].astype(float).values
        for i in range(n):
            hist = self.vol_hist.get(syms[i])
            if hist is None or not np.isfinite(now[i]):
                continue
            d, _, close = hist
            pos = int(np.searchsorted(d, dates[i], side="left"))
            for k, arr in ((10, r10), (60, r60)):
                j = pos - k
                if 0 <= j < len(close) and np.isfinite(close[j]) and close[j] > 0:
                    arr[i] = now[i] / close[j] - 1.0
        return self._norm(r10, rows["ret_20"].astype(float).values, r60, rows["vol_20"].astype(float).values)

    def _raw_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p_full = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        if self.has_recent:
            p_rec = self.clf_recent.predict_proba(rows[FEATURES])[:, 1].astype(float)
            p_lgb = (1.0 - self.RECENT_WEIGHT) * p_full + self.RECENT_WEIGHT * p_rec
        else:
            p_lgb = p_full
        p_lr = self.lr.predict_proba(self._X(rows))[:, 1].astype(float)
        if self.has_trend:
            s = self._score(self._trend_X(rows))
            p_tr = 1.0 / (1.0 + np.exp(-(self.t_a + self.t_b * s)))
            p = self.LGB_WEIGHT * p_lgb + self.LR_WEIGHT * p_lr + self.TREND_WEIGHT * p_tr
        else:
            w = self.LGB_WEIGHT + self.LR_WEIGHT
            p = (self.LGB_WEIGHT * p_lgb + self.LR_WEIGHT * p_lr) / w
        return np.clip(p, 0.0, 1.0)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self._raw_proba(rows).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
