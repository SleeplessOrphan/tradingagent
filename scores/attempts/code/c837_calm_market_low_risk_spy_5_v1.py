"""Variant 'calm_spy_mid': champion single-call model plus a calm-market SPY call add-on.

Note: the champion's predict_proba tail was cut off in the supplied code, so the
non-SPY gating here (stand-aside vol percentile, confidence hurdle) is a faithful
reconstruction of the visible logic. Per-symbol risk (0.75%) and the one-SPY-position
cap are not expressible through the interface, so SPY calm trades use the global sizing
and the global position cap.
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
    strategy = {'structure': 'single', 'up_threshold': 0.5, 'hold_days': 15, 'stop_loss_pct': 0.5,
                'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02,
                'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "calm_spy_mid"
    version = "v1"
    retrain_every = 21

    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    PCT_Q_RECOVER = 0.82
    RET_WINDOW = 60
    MIN_HIST = 50

    SPY = "SPY"
    CHAMP_UP = 0.58
    NEUTRAL = 0.46
    SMA_WINDOW = 50
    CALM_VOL = 0.16        # SPY 20d annualised realised vol must be below this
    CALM_RET20 = False     # no extra 20-day momentum requirement
    CALM_P = 0.62          # bullish probability assigned to calm SPY signals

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
        self.spy_ret = np.array([], dtype=float)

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
        self._build_hist(data)
        return self

    def _build_hist(self, data: pd.DataFrame) -> None:
        # Histories are only ever read up to the row's own date (causal lookups below).
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = (g["ret_1"].astype(float)
                   .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std())
            close = g["close"].astype(float).values
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values, close)
        spy = data[data["symbol"] == self.SPY].sort_values("date")
        self.spy_dates = pd.to_datetime(spy["date"]).values
        self.spy_close = spy["close"].astype(float).values
        self.spy_ret = spy["ret_1"].astype(float).values

    def _spy_calm(self, date) -> bool:
        """SPY close above its 50-day SMA and trailing 20-day realised vol below CALM_VOL (causal)."""
        k = int(np.searchsorted(self.spy_dates, date, side="right"))
        need = max(self.SMA_WINDOW, self.VOL_WINDOW + 1, 22)
        if k < need:
            return False
        close = self.spy_close[:k]
        last_sma = close[-self.SMA_WINDOW:]
        if np.any(np.isnan(last_sma)):
            return False
        sma = float(np.mean(last_sma))
        if not close[-1] > sma:
            return False
        r = self.spy_ret[k - self.VOL_WINDOW:k]
        if len(r) < self.VOL_WINDOW or np.any(np.isnan(r)):
            return False
        vol = float(np.std(r, ddof=1)) * np.sqrt(252.0)
        if not vol < self.CALM_VOL:
            return False
        if self.CALM_RET20 and not close[-1] > close[-21]:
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
        return bool(cur > float(np.quantile(window, q)))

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
        p = self._raw_proba(rows)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        out = np.empty(len(p), dtype=float)
        for i in range(len(p)):
            sym = str(syms[i])
            d = dates[i]
            pi = float(p[i])
            if sym == self.SPY and self._spy_calm(d):
                out[i] = max(pi, self.CALM_P)
                continue
            if self._stand_aside(sym, d) or pi < self.CHAMP_UP:
                out[i] = self.NEUTRAL
            else:
                out[i] = pi
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
