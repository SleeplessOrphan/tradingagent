"""Challenger: champion v9 + crash-search skip, with a WEAK deflow IV-minus-RV filter:
stand aside when (VIX - rv20) > 8 vol points AND VIX 252-day rank > 0.75."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "deflow_ivrv_weak"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0
    GAP_THR = 8.0        # VIX minus rv20 (vol points)
    RANK_THR = 0.75      # VIX 252d percentile rank
    RANK_WIN = 252
    RANK_MIN = 60

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.rv_hist = {}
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
        self.rv_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            dts = pd.to_datetime(g["date"]).values
            sd = g["ret_1"].astype(float).rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std()
            self.vol_hist[sym] = (dts, sd.values)
            self.rv_hist[sym] = (dts, (sd * np.sqrt(252) * 100.0).values)

    def _build_vix(self, data: pd.DataFrame) -> None:
        if "mk_vix" not in data:
            self.vix_dates = np.array([], dtype="datetime64[ns]")
            self.vix_vals = np.array([], dtype=float)
            return
        s = data.groupby("date")["mk_vix"].mean().sort_index()
        self.vix_dates = pd.to_datetime(s.index).values
        self.vix_vals = s.values.astype(float)

    def _stand_aside(self, sym, date) -> bool:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v = hist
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

    def _deflow(self, sym, date, vix) -> bool:
        if vix is None or np.isnan(vix):
            return False
        hist = self.rv_hist.get(sym)
        if hist is None:
            return False
        d, rv = hist
        j = int(np.searchsorted(d, date, side="right")) - 1
        if j < 0 or d[j] != date or np.isnan(rv[j]):
            return False
        if vix - rv[j] <= self.GAP_THR:
            return False
        k = int(np.searchsorted(self.vix_dates, date, side="right"))
        w = self.vix_vals[max(0, k - self.RANK_WIN):k]
        w = w[~np.isnan(w)]
        if len(w) < self.RANK_MIN:
            return False
        rank = float(np.mean(w <= vix))
        return bool(rank > self.RANK_THR)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
            elif self._deflow(syms[i], dates[i], vix[i]):
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
