"""Challenger: calm-uptrend SPY bullish gate (strong filter) on the v13 champion model.

Reconstruction note: the champion's blend (92/8 LightGBM/LR, 70/30 full/recent LightGBM), trailing-vol
stand-aside and crash-search skip are reproduced here. The strategy dict is global, so SPY cannot run bull
put spreads while other symbols run single calls. This variant keeps the single-option structure and only
changes SPY's signal: when SPY closes above its 50-day SMA, its 20-day return is positive, and its 20-day
realised vol (annualised) is below RV_MAX, a model probability of at least 0.5 is lifted to CALM_P
(bullish). A bearish model signal in a calm uptrend is set to neutral. The crash-search skip still applies
to bullish signals.
Strong filter: RV_MAX 0.14, CALM_P 0.66, 20-day momentum required.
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
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "calm_spy_strong"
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

    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

    # calm uptrend gate (SPY only)
    SPY = "SPY"
    SMA_WINDOW = 50
    RV_MAX = 0.14
    CALM_P = 0.66
    REQUIRE_MOM = True
    MOM_WINDOW = 20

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
        self.spy_dates = np.array([], dtype="datetime64[ns]")
        self.spy_close = np.array([], dtype=float)
        self.spy_sma = np.array([], dtype=float)
        self.spy_rv = np.array([], dtype=float)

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
        g = data[data["symbol"] == self.SPY].sort_values("date")
        if len(g) == 0:
            self.spy_dates = np.array([], dtype="datetime64[ns]")
            self.spy_close = np.array([], dtype=float)
            self.spy_sma = np.array([], dtype=float)
            self.spy_rv = np.array([], dtype=float)
            return
        self.spy_dates = pd.to_datetime(g["date"]).values
        close = g["close"].astype(float)
        self.spy_close = close.values
        self.spy_sma = close.rolling(self.SMA_WINDOW, min_periods=self.SMA_WINDOW).mean().values
        rv = g["ret_1"].astype(float).rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std()
        self.spy_rv = rv.values * np.sqrt(252.0)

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

    def _calm_uptrend(self, date) -> bool:
        if len(self.spy_dates) == 0:
            return False
        k = int(np.searchsorted(self.spy_dates, date, side="right")) - 1
        if k < 0:
            return False
        c = self.spy_close[k]
        sma = self.spy_sma[k]
        rv = self.spy_rv[k]
        if np.isnan(c) or np.isnan(sma) or np.isnan(rv):
            return False
        if not (c > sma and rv < self.RV_MAX):
            return False
        if self.REQUIRE_MOM:
            j = k - self.MOM_WINDOW
            if j < 0:
                return False
            cj = self.spy_close[j]
            if np.isnan(cj) or cj <= 0 or c / cj - 1.0 <= 0:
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
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        if self.CRASH_COL in rows:
            crash = rows[self.CRASH_COL].astype(float).values
        else:
            crash = np.full(len(p), np.nan)
        for i in range(len(p)):
            sym = syms[i]
            d = dates[i]
            if self._stand_aside(sym, d):
                p[i] = 0.5
                continue
            if sym == self.SPY and self._calm_uptrend(d):
                if p[i] >= 0.5:
                    p[i] = max(p[i], self.CALM_P)
                else:
                    p[i] = 0.5
            if p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] > self.CRASH_X:
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
