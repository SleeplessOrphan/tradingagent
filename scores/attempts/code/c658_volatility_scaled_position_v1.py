"""Variant A (medium): vol-scaled sizing via confidence channel. The strategy's size_by_confidence multiplier
is |p-0.5|/0.2 (clamped 0.25..1), so after the champion's filters we re-encode p_up so that the multiplier equals
target_risk / base_risk, with target_risk = clip(0.023 * 0.25 / max(rv20, 0.10), 0.015, 0.030)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.03, 'size_by_confidence': True}
    name = "vol_otm_volscaled_medium"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0
    UP_T = 0.58
    DOWN_T = 0.42
    BASE_RISK = 0.03
    REF_VOL = 0.25
    VOL_FLOOR = 0.10
    RISK_MIN = 0.015
    RISK_MAX = 0.030
    RISK_AT_REF = 0.023

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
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
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values)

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

    def _rv_ann(self, sym, date):
        hist = self.vol_hist.get(sym)
        if hist is None:
            return np.nan
        d, v = hist
        idx = int(np.searchsorted(d, date, side="right"))  # includes the row's own date (close known)
        if idx < 1:
            return np.nan
        return float(v[idx - 1]) * np.sqrt(252.0)

    def _target_risk(self, rv):
        r = self.RISK_AT_REF * (self.REF_VOL / max(rv, self.VOL_FLOOR))
        return float(np.clip(r, self.RISK_MIN, self.RISK_MAX))

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
            if p[i] >= self.UP_T or p[i] <= self.DOWN_T:
                rv = self._rv_ann(syms[i], dates[i])
                if np.isnan(rv):
                    m = self.RISK_AT_REF / self.BASE_RISK
                else:
                    m = self._target_risk(rv) / self.BASE_RISK
                m = float(np.clip(m, 0.41, 1.0))
                sign = 1.0 if p[i] >= self.UP_T else -1.0
                p[i] = 0.5 + sign * 0.2 * m
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
