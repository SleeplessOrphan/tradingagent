"""Challenger: v13 champion plus a calm-uptrend trigger for SPY (variant A, weakest filter).

Everything in the champion is kept: the 92/8 LightGBM/LR blend, the 70/30 full/recent LightGBM, the
trailing-vol stand-aside, the crash-search skip, OTM single options, and SPY trading through the Deflow
volatility-premium gate.

New: if SPY does not pass the Deflow gate, it can still trade in a calm uptrend. All of these must hold:
  - SPY close > its 50-day SMA (closes up to the row's own date)
  - SPY 20-day annualised realised vol <= 15%
  - VIX < 18
  - the crash-search skip is not active
When they hold, SPY p_up is raised to at least 0.60.

Limits of this implementation. `strategy` is one class-level dict that applies to every symbol, so SPY
cannot use its own bull put credit spread or its own 1.5% risk. A calm-uptrend SPY trade therefore uses
the champion's single-option settings (a 2% OTM call, 35 DTE, 15-day hold, 50% stop). The floor is 0.60
rather than 0.525 because the default up_threshold is 0.58: a 0.525 floor would never open a trade.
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
    name = "v13_spy_calm_uptrend_a"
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

    # Deflow SPY gate
    SPY = "SPY"
    VRP_MARGIN = 2.0
    IVR_MIN = 0.40
    IVR_WINDOW = 252
    IVR_MIN_HIST = 60

    # Calm-uptrend SPY trigger
    CALM_SMA = 50
    CALM_RV_MAX = 15.0        # annualised pct; None = no check
    CALM_PCT_MAX = None       # RV20 percentile over PCT_WINDOW; None = no check
    CALM_VIX_MAX = 18.0
    CALM_TERM_MAX = None      # VIX/VIX3M; None = no check
    CALM_REQ_SMA10 = False    # require sma10 > sma50
    CALM_REQ_MODEL = False    # require raw model p_up >= 0.5
    CALM_FORCE = 0.60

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
        self.vix_dates = np.array([], dtype="datetime64[ns]")
        self.vix_vals = np.array([], dtype=float)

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
        self._build_vix(data)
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

    def _build_vix(self, data: pd.DataFrame) -> None:
        if "mk_vix" not in data:
            self.vix_dates = np.array([], dtype="datetime64[ns]")
            self.vix_vals = np.array([], dtype=float)
            return
        v = data[["date", "mk_vix"]].copy()
        v["date"] = pd.to_datetime(v["date"])
        v["mk_vix"] = v["mk_vix"].astype(float)
        v = v.dropna(subset=["mk_vix"])
        s = v.groupby("date")["mk_vix"].first().sort_index()
        self.vix_dates = s.index.values
        self.vix_vals = s.values.astype(float)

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

    def _spy_rv_pct(self, date) -> float:
        hist = self.vol_hist.get(self.SPY)
        if hist is None:
            return np.nan
        d, v, _ = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < 0:
            return np.nan
        return float(v[idx]) * np.sqrt(252.0) * 100.0

    def _iv_rank(self, date, vix_now) -> float:
        k = int(np.searchsorted(self.vix_dates, date, side="left"))
        past = self.vix_vals[max(0, k - (self.IVR_WINDOW - 1)):k]
        if len(past) + 1 < self.IVR_MIN_HIST:
            return np.nan
        allv = np.append(past, vix_now)
        lo, hi = float(np.min(allv)), float(np.max(allv))
        if hi <= lo:
            return np.nan
        return (vix_now - lo) / (hi - lo)

    def _deflow_ok(self, date, vix_now) -> bool:
        if vix_now is None or np.isnan(vix_now):
            return False
        rv = self._spy_rv_pct(date)
        if np.isnan(rv) or vix_now < rv + self.VRP_MARGIN:
            return False
        ivr = self._iv_rank(date, vix_now)
        return bool(not np.isnan(ivr) and ivr >= self.IVR_MIN)

    def _calm_uptrend(self, date, vix_now, term_now, s10_50, p_raw) -> bool:
        hist = self.vol_hist.get(self.SPY)
        if hist is None:
            return False
        if vix_now is None or np.isnan(vix_now) or vix_now >= self.CALM_VIX_MAX:
            return False
        if self.CALM_TERM_MAX is not None:
            if np.isnan(term_now) or term_now >= self.CALM_TERM_MAX:
                return False
        if self.CALM_REQ_SMA10 and (np.isnan(s10_50) or s10_50 <= 0):
            return False
        if self.CALM_REQ_MODEL and p_raw < 0.5:
            return False
        d, v, close = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < self.CALM_SMA - 1:
            return False
        seg = close[idx - self.CALM_SMA + 1: idx + 1]
        c = close[idx]
        if np.isnan(c) or np.isnan(seg).any():
            return False
        if not c > float(np.mean(seg)):
            return False
        cur = v[idx]
        if np.isnan(cur):
            return False
        if self.CALM_RV_MAX is not None and cur * np.sqrt(252.0) * 100.0 > self.CALM_RV_MAX:
            return False
        if self.CALM_PCT_MAX is not None:
            w = v[max(0, idx - self.PCT_WINDOW + 1): idx + 1]
            w = w[~np.isnan(w)]
            if len(w) < self.MIN_HIST:
                return False
            if float(np.mean(w <= cur)) > self.CALM_PCT_MAX:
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
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(n, np.nan)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        term = rows["mk_vix_term"].astype(float).values if "mk_vix_term" in rows else np.full(n, np.nan)
        s1050 = rows["sma10_vs_50"].astype(float).values if "sma10_vs_50" in rows else np.full(n, np.nan)
        for i in range(n):
            sym = syms[i]
            crash_on = (not np.isnan(crash[i])) and crash[i] >= self.CRASH_X
            if sym == self.SPY:
                if self._deflow_ok(dates[i], vix[i]):
                    if self._stand_aside(sym, dates[i]):
                        p[i] = 0.5
                    elif p[i] > 0.5 and crash_on:
                        p[i] = 0.5
                elif (not crash_on) and (not self._stand_aside(sym, dates[i])) and self._calm_uptrend(
                        dates[i], vix[i], term[i], s1050[i], p[i]):
                    p[i] = max(p[i], self.CALM_FORCE)
                else:
                    p[i] = 0.5
                continue
            if self._stand_aside(sym, dates[i]):
                p[i] = 0.5
                continue
            if p[i] > 0.5 and crash_on:
                p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
