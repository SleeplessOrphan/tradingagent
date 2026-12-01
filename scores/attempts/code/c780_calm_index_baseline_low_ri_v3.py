"""Calm SPY baseline overlay on the v13-style champion.

Champion base: 92/8 LightGBM/logistic blend (70/30 full/recent LightGBM), trailing-vol stand-aside,
crash-search skip, OTM single options. Overlay: SPY gets a bullish probability floor when it is calm
(20-day realised vol below VOL_MAX annualised, close above its 50-day SMA). Variant c is the strongest:
a higher floor applied to any non-bearish SPY signal, a rising-trend requirement, and the idea's
timing settings (shorter hold, 30-DTE target, slightly OTM strike).

Limitation: `strategy` is one global dict, so the overlay cannot have its own sizing, max position
count or DTE. Its timing settings apply to every symbol, and its trades are sized like every other trade.
"""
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
    strategy = {'structure': 'single', 'hold_days': 10, 'stop_loss_pct': 0.5, 'target_dte': 30, 'min_dte': 20,
                'max_dte': 45, 'strike_offset_pct': 0.01, 'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "calm_spy_overlay_c"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    PCT_Q_RECOVER = 0.82
    RET_WINDOW = 60
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"

    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

    UP = 0.58
    DOWN = 0.42

    SPY = "SPY"
    VOL_MAX = 0.16
    OVERLAY_P = 0.62
    OVERLAY_MODE = "floor"
    TREND_RISING = True
    SMA_N = 50

    def __init__(self):
        self.clf = self._make_lgb()
        self.clf_recent = self._make_lgb()
        self.has_recent = False
        self.lr = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=self.LR_C, max_iter=500)),
        ])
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

    def _spy_calm(self, date) -> bool:
        hist = self.vol_hist.get(self.SPY)
        if hist is None:
            return False
        d, v, close = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        need = self.SMA_N + (20 if self.TREND_RISING else 0)
        if idx < need:
            return False
        cur = v[idx]
        if np.isnan(cur) or cur * np.sqrt(252.0) >= self.VOL_MAX:
            return False
        seg = close[idx - self.SMA_N + 1: idx + 1]
        if np.any(np.isnan(seg)):
            return False
        sma = float(seg.mean())
        if not (close[idx] > sma):
            return False
        if self.TREND_RISING:
            prev = close[idx - self.SMA_N - 19: idx - 19]
            if np.any(np.isnan(prev)) or float(prev.mean()) >= sma:
                return False
        return True

    def _raw_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p_full = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        if self.has_recent:
            p_rec = self.clf_recent.predict_proba(rows[FEATURES])[:, 1].astype(float)
            p_lgb = (1.0 - self.RECENT_WEIGHT) * p_full + self.RECENT_WEIGHT * p_rec
        else:
            p_lgb = p_full
        p_lr = self.lr.predict_proba(self._X(rows))[:, 1].astype(float)
        return np.clip(self.LGB_WEIGHT * p_lgb + (1.0 - self.LGB_WEIGHT) * p_lr, 0.0, 1.0)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self._raw_proba(rows).copy()
        n = len(p)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        if self.CRASH_COL in rows.columns:
            crash = rows[self.CRASH_COL].astype(float).values
        else:
            crash = np.zeros(n)
        for i in range(n):
            sym = syms[i]
            date = dates[i]
            if self._stand_aside(sym, date):
                p[i] = 0.5
                continue
            if sym == self.SPY and self._spy_calm(date):
                pi = p[i]
                if self.OVERLAY_MODE == "neutral":
                    if self.DOWN < pi < self.UP:
                        p[i] = self.OVERLAY_P
                else:
                    if pi >= self.DOWN:
                        p[i] = max(pi, self.OVERLAY_P)
            if p[i] >= self.UP and not np.isnan(crash[i]) and crash[i] > 0:
                p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
