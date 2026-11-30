"""Challenger: champion v12 (LightGBM + trailing-vol stand-aside, OTM single calls, crash-search skip, 60d recovery
relaxation) plus the VIX term-structure signal.

Variant A (as specified): two new LightGBM features, vix_term_ratio = VIX / VIX3M (missing -> 1.0) and
iv_rv_spread = VIX - annualised 20-day realised vol of the symbol (vol points). Calls are skipped (p -> 0.5) on
days when vix_term_ratio > 1.05 (backwardation / acute panic). All other v12 settings are unchanged."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.021, 'max_open_positions': 6}
    name = "vix_term_feat_filter105"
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
    USE_NEW_FEATURES = True
    TERM_MAX = 1.05
    BLOCK_ALL = False

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.vol_scale = 100.0 * np.sqrt(252.0)

    # ---------- features ----------
    @staticmethod
    def _col(rows: pd.DataFrame, name: str) -> np.ndarray:
        if name in rows:
            return rows[name].astype(float).values
        return np.full(len(rows), np.nan)

    def _term_ratio(self, rows: pd.DataFrame) -> np.ndarray:
        t = self._col(rows, "mk_vix_term")
        return np.where(np.isnan(t), 1.0, t)

    def _matrix(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[FEATURES].astype(float).copy()
        if self.USE_NEW_FEATURES:
            X["vix_term_ratio"] = self._term_ratio(rows)
            vix = self._col(rows, "mk_vix")
            rv = rows["vol_20"].astype(float).values * self.vol_scale
            X["iv_rv_spread"] = vix - rv
        return X

    def _set_vol_scale(self, train: pd.DataFrame) -> None:
        med = float(np.nanmedian(train["vol_20"].astype(float).values)) if len(train) else np.nan
        if np.isnan(med):
            self.vol_scale = 100.0 * np.sqrt(252.0)
        elif med < 0.08:          # daily std of returns
            self.vol_scale = 100.0 * np.sqrt(252.0)
        elif med < 3.0:           # annualised fraction
            self.vol_scale = 100.0
        else:                     # already in vol points
            self.vol_scale = 1.0

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self._set_vol_scale(train)
        self.clf.fit(self._matrix(train), train["y"].astype(int))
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
        p = self.clf.predict_proba(self._matrix(rows))[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = self._col(rows, self.CRASH_COL)
        term = self._term_ratio(rows)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif term[i] > self.TERM_MAX and (self.BLOCK_ALL or p[i] > 0.5):
                p[i] = 0.5
            elif p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
