"""Challenger: champion + weak vol-premium filter (VIX IV-rank <= 0.70 and VIX <= RV20 + 8)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "vol_otm_ivrank_weak"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    RANK_WINDOW = 252
    RANK_MAX = 0.70
    VIX_MARGIN = 8.0      # require VIX <= RV20 + margin (vol points)
    MIN_RANK_HIST = 60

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
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values)

    def _build_vix(self, data: pd.DataFrame) -> None:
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

    @staticmethod
    def _pts(x):
        return x * 100.0 if x < 3.0 else x

    def _vol_premium_block(self, sym, date, vix_now) -> bool:
        if vix_now is None or np.isnan(vix_now):
            return False
        # VIX rank over trailing window, causal (dates <= row date)
        idx = int(np.searchsorted(self.vix_dates, date, side="right"))
        w = self.vix_vals[max(0, idx - self.RANK_WINDOW):idx]
        w = w[~np.isnan(w)]
        w = np.append(w, vix_now) if (idx == 0 or self.vix_dates[idx - 1] < date) else w
        if len(w) >= self.MIN_RANK_HIST:
            lo, hi = float(np.min(w)), float(np.max(w))
            rank = (vix_now - lo) / (hi - lo) if hi > lo else 0.5
            if rank > self.RANK_MAX:
                return True
        # VIX vs RV20 (vol points)
        hist = self.vol_hist.get(sym)
        if hist is not None:
            d, v = hist
            j = int(np.searchsorted(d, date, side="right"))
            if j > 0 and not np.isnan(v[j - 1]):
                rv = float(v[j - 1]) * np.sqrt(252.0) * 100.0
                if self._pts(vix_now) > rv + self.VIX_MARGIN:
                    return True
        return False

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        vix = rows["mk_vix"].astype(float).values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]) \
                    or self._vol_premium_block(syms[i], dates[i], vix[i]):
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
