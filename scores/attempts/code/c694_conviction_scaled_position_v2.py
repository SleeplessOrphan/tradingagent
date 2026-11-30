"""Challenger: champion v9 with conviction-scaled sizing. Conviction is the forecast's rank among the
training-set forecasts that crossed the same threshold (an empirical CDF built from training rows only).
Risk runs from 1.9% to 2.7%, with a 6-position cap.

Which trades are taken is unchanged:
- The thresholds are written out at the default values (0.58 / 0.42).
- Remapped forecasts never cross back over their threshold.
- Stand-aside forecasts stay at exactly 0.5.

Ranking against the training forecasts adapts to however spread out the model's probabilities happen to be,
instead of using a fixed probability span.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.0475,
                'size_by_confidence': True, 'up_threshold': 0.58, 'down_threshold': 0.42,
                'max_open_positions': 6}
    name = "conv_size_ecdf_19_27_mo6"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0

    UP = 0.58
    DOWN = 0.42
    BASE_R = 0.0475
    RISK_LO = 0.019
    RISK_HI = 0.027
    SPAN = 0.03          # fallback linear span when too few training forecasts cross a threshold
    MIN_REF = 30
    EPS = 2e-4

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.ref_up = np.array([])
        self.ref_dn = np.array([])

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        pt = self.clf.predict_proba(train[FEATURES])[:, 1].astype(float)
        self.ref_up = np.sort(pt[pt >= self.UP])
        self.ref_dn = np.sort(self.DOWN - pt[pt <= self.DOWN])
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

    def _conviction(self, p: float, bull: bool) -> float:
        if bull:
            ref, x = self.ref_up, p
        else:
            ref, x = self.ref_dn, self.DOWN - p
        if len(ref) >= self.MIN_REF:
            return float(np.searchsorted(ref, x, side="right")) / float(len(ref))
        dist = (p - self.UP) if bull else (self.DOWN - p)
        return float(np.clip(dist / self.SPAN, 0.0, 1.0))

    def _remap(self, p: float) -> float:
        if p >= self.UP:
            bull = True
        elif p <= self.DOWN:
            bull = False
        else:
            return p
        c = float(np.clip(self._conviction(p, bull), 0.0, 1.0))
        risk = self.RISK_LO + c * (self.RISK_HI - self.RISK_LO)
        dist = 0.2 * risk / self.BASE_R
        if bull:
            return float(min(max(0.5 + dist, self.UP + self.EPS), 0.99))
        return float(max(min(0.5 - dist, self.DOWN - self.EPS), 0.01))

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
            else:
                p[i] = self._remap(p[i])
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
