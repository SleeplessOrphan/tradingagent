"""Challenger: v13 champion plus a calm-uptrend SPY call overlay (medium variant, planner's spec thresholds).

SPY trades only while SPY closes above its 50-day SMA and its 20-day realised vol is below 14%.
While calm, the SPY probability is floored at 0.60 so the normal single-call rules apply.
Otherwise SPY is set to 0.5 (no trade). The stand-aside rule and crash-search skip apply as before.

Approximation: `strategy` is one dict for every symbol, so SPY uses the champion's single-call settings
(2% OTM, 25-50 DTE, 2.18% risk) rather than the planned 1% OTM, 45 DTE, 0.75% risk. Tech and QQQ are unchanged."""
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
    name = "calm_spy_medium"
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
    UP_TH = 0.58

    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

    # Calm-uptrend SPY overlay
    SPY = "SPY"
    CALM_RV_MAX = 14.0      # SPY 20d realised vol (annualised pct) must be below this
    CALM_SMA_N = 50         # SPY close must be above this simple moving average
    CALM_P = 0.60           # probability floor used while calm (forces a bullish signal)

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
        self.spy = None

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
        self._build_spy(data)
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

    def _build_spy(self, data: pd.DataFrame) -> None:
        self.spy = None
        s = data[data["symbol"] == self.SPY]
        if len(s) == 0:
            return
        s = s.sort_values("date")
        d = pd.to_datetime(s["date"]).values
        close = s["close"].astype(float).values
        vol = (
            s["ret_1"].astype(float)
            .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
            .std()
            .values
        )
        rv = vol * np.sqrt(252.0) * 100.0
        self.spy = (d, close, rv)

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
        if self.spy is None:
            return False
        d, close, rv = self.spy
        idx = int(np.searchsorted(d, date, side="right")) - 1
        n = self.CALM_SMA_N
        if idx < n - 1:
            return False
        c, r = close[idx], rv[idx]
        if np.isnan(c) or np.isnan(r):
            return False
        w = close[idx - n + 1: idx + 1]
        if np.any(np.isnan(w)):
            return False
        sma = float(np.mean(w))
        return bool(c > sma and r < self.CALM_RV_MAX)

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
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        if self.CRASH_COL in rows:
            crash = rows[self.CRASH_COL].astype(float).values
        else:
            crash = np.full(len(p), np.nan)
        for i in range(len(p)):
            d = dates[i]
            if syms[i] == self.SPY:
                if self._spy_calm(d):
                    p[i] = max(p[i], self.CALM_P)
                else:
                    p[i] = 0.5
            else:
                if self._stand_aside(syms[i], d):
                    p[i] = 0.5
            if p[i] >= self.UP_TH and not np.isnan(crash[i]) and crash[i] > self.CRASH_X:
                p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
