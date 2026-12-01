"""Challenger: v13 champion plus a calm-regime SPY call add-on (variant A, medium filter).

Strategy settings are one class-level dict, so the SPY-only DTE/strike/hold settings from the idea cannot
be applied to SPY alone. This variant keeps the champion strategy for every symbol. For SPY only, when
SPY closes above its 50-day SMA and 20-day annualised realised vol is below 16%, the bullish probability
is floored at 0.62, which produces the same single-call entry the champion uses for bullish signals.
Stand-aside and the crash-search skip still apply."""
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
    name = "v13_spy_calm_call_mid"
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
    UP_T = 0.58

    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

    # Calm-regime SPY add-on
    SPY = "SPY"
    SMA_WINDOW = 50
    CALM_RV_MAX = 0.16
    CALM_RET20_MIN = None
    CALM_OVERRIDE = 0.62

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
        self.spy_hist = None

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
        g = data[data["symbol"] == self.SPY]
        if len(g) == 0:
            self.spy_hist = None
            return
        g = g[["date", "close"]].copy()
        g["date"] = pd.to_datetime(g["date"])
        g = g.drop_duplicates("date").sort_values("date")
        c = g["close"].astype(float).reset_index(drop=True)
        r1 = c.pct_change()
        sma = c.rolling(self.SMA_WINDOW, min_periods=self.SMA_WINDOW).mean()
        rv = r1.rolling(20, min_periods=20).std() * np.sqrt(252.0)
        ret20 = c / c.shift(20) - 1.0
        self.spy_hist = (g["date"].values, c.values, sma.values, rv.values, ret20.values)

    def _calm(self, date) -> bool:
        h = self.spy_hist
        if h is None:
            return False
        d, close, sma, rv, ret20 = h
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < 0:
            return False
        c, s, v, r = close[idx], sma[idx], rv[idx], ret20[idx]
        if np.isnan(c) or np.isnan(s) or np.isnan(v):
            return False
        if not (c > s and v < self.CALM_RV_MAX):
            return False
        if self.CALM_RET20_MIN is not None:
            if np.isnan(r) or r < self.CALM_RET20_MIN:
                return False
        return True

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
        crash = (rows[self.CRASH_COL].astype(float).values
                 if self.CRASH_COL in rows else np.full(len(p), np.nan))
        for i in range(len(p)):
            sym = syms[i]
            d = dates[i]
            if sym == self.SPY and self._calm(d):
                p[i] = max(p[i], self.CALM_OVERRIDE)
            if self._stand_aside(sym, d):
                p[i] = 0.5
                continue
            if p[i] >= self.UP_T and not np.isnan(crash[i]) and crash[i] > self.CRASH_X:
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
