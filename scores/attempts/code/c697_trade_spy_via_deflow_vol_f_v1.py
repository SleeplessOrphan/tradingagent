"""Challenger: v12 champion + Deflow volatility-overpricing stand-aside (spec thresholds).

Keeps the champion's LightGBM model, trailing-vol stand-aside with 60-day recovery, crash-search skip,
SPY exclusion and strategy settings. Adds: if VIX > VIX3M (mk_vix_term > 1), the VIX rank over the trailing
252 days (dates strictly before the row) is > 0.55, and VIX minus the symbol's 20-day annualised realised vol
(up to t-1, in vol points) is > 2.0, stand aside (p = 0.5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.021, 'max_open_positions': 6}
    name = "deflow_volprem_r55_g2"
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

    # Deflow filter
    TERM_THR = 1.0
    VIX_RANK_WINDOW = 252
    VIX_RANK_MIN_HIST = 60
    VIX_RANK_THR = 0.55
    GAP_THR = 2.0
    BULL_ONLY = False

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.vix_dates = np.array([], dtype="datetime64[ns]")
        self.vix_vals = np.array([], dtype=float)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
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
        if "mk_vix" not in data.columns:
            self.vix_dates = np.array([], dtype="datetime64[ns]")
            self.vix_vals = np.array([], dtype=float)
            return
        s = data[["date", "mk_vix"]].dropna()
        if len(s) == 0:
            self.vix_dates = np.array([], dtype="datetime64[ns]")
            self.vix_vals = np.array([], dtype=float)
            return
        s = s.assign(date=pd.to_datetime(s["date"])).groupby("date")["mk_vix"].first().sort_index()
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

    def _rv20(self, sym, date) -> float:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return np.nan
        d, v, _ = hist
        idx = int(np.searchsorted(d, date, side="left"))
        if idx < 1:
            return np.nan
        rv = float(v[idx - 1]) * np.sqrt(252.0) * 100.0
        if not np.isfinite(rv):
            return np.nan
        if rv > 500.0:  # ret_1 given in percent rather than decimals
            rv /= 100.0
        return rv

    def _vix_rank(self, date, vix) -> float:
        if np.isnan(vix) or len(self.vix_dates) == 0:
            return np.nan
        idx = int(np.searchsorted(self.vix_dates, date, side="left"))
        window = self.vix_vals[max(0, idx - self.VIX_RANK_WINDOW):idx]
        window = window[~np.isnan(window)]
        if len(window) < self.VIX_RANK_MIN_HIST:
            return np.nan
        return float(np.mean(window < vix))

    def _deflow_overpriced(self, sym, date, vix, term) -> bool:
        if np.isnan(vix) or np.isnan(term) or term <= self.TERM_THR:
            return False
        rank = self._vix_rank(date, vix)
        if np.isnan(rank) or rank <= self.VIX_RANK_THR:
            return False
        rv = self._rv20(sym, date)
        if np.isnan(rv):
            return False
        return bool(vix - rv > self.GAP_THR)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        n = len(p)
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(n, np.nan)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        term = rows["mk_vix_term"].astype(float).values if "mk_vix_term" in rows else np.full(n, np.nan)
        for i in range(n):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
            elif (not self.BULL_ONLY or p[i] > 0.5) and self._deflow_overpriced(syms[i], dates[i], vix[i], term[i]):
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
