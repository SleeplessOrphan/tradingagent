"""Challenger: champion v11 forecasts traded as Deflow credit spreads, with the full Deflow volatility-regime filter.

Variant B (medium/full filter): a signal is traded only when vol is rich. That means VIX >= the underlying's
20-day annualised realised vol + 2.0 vol points, AND VIX sits at or above the 40th percentile of its trailing
252 days (IV rank >= 0.40). If either input is missing, the filter does not fire and the signal is kept.
Strategy settings: short leg 3% OTM, 4% wide, about 32 DTE (21-45). Take profit at 60%, stop at 50% of max
loss, hold up to 20 days, at most 6 open positions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {
        'structure': 'credit', 'strike_offset_pct': 0.03, 'spread_width_pct': 0.04,
        'target_dte': 32, 'min_dte': 21, 'max_dte': 45, 'hold_days': 20,
        'profit_take_pct': 0.60, 'stop_loss_pct': 0.50, 'risk_per_trade_pct': 0.023,
        'max_open_positions': 6,
    }
    name = "deflow_credit_fullregime"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0

    # Deflow regime filter
    USE_PREMIUM = True
    IV_PREMIUM_PTS = 2.0
    USE_RANK = True
    RANK_WINDOW = 252
    RANK_MIN_HIST = 60
    RANK_MIN = 0.40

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
        if "mk_vix" not in data:
            self.vix_dates = np.array([], dtype="datetime64[ns]")
            self.vix_vals = np.array([], dtype=float)
            return
        s = data[["date", "mk_vix"]].copy()
        s["date"] = pd.to_datetime(s["date"])
        s["mk_vix"] = s["mk_vix"].astype(float)
        daily = s.groupby("date")["mk_vix"].median().sort_index()
        self.vix_dates = daily.index.values
        self.vix_vals = daily.values.astype(float)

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

    def _rv_ann(self, sym, date) -> float:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return np.nan
        d, v = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1  # up to and including row date
        if idx < 0:
            return np.nan
        return float(v[idx]) * np.sqrt(252.0) * 100.0

    def _vix_rank(self, date, cur_vix) -> float:
        if len(self.vix_dates) == 0 or np.isnan(cur_vix):
            return np.nan
        idx = int(np.searchsorted(self.vix_dates, date, side="right"))
        window = self.vix_vals[max(0, idx - self.RANK_WINDOW):idx]
        window = window[~np.isnan(window)]
        if len(window) < self.RANK_MIN_HIST:
            return np.nan
        return float(np.mean(window <= cur_vix))

    def _vol_not_rich(self, sym, date, vix) -> bool:
        """True when the regime is clearly NOT rich (missing data never blocks)."""
        if np.isnan(vix):
            return False
        if self.USE_PREMIUM:
            rv = self._rv_ann(sym, date)
            if not np.isnan(rv) and vix < rv + self.IV_PREMIUM_PTS:
                return True
        if self.USE_RANK:
            rk = self._vix_rank(date, vix)
            if not np.isnan(rk) and rk < self.RANK_MIN:
                return True
        return False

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
            elif self._vol_not_rich(syms[i], dates[i], vix[i]):
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
