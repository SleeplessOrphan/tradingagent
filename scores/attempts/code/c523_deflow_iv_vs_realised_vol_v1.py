"""Challenger: champion (LightGBM + trailing-vol stand-aside, OTM single calls) plus a Deflow IV-richness entry filter (weak)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "deflow_iv_weak"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20      # realized vol window (trading days)
    PCT_WINDOW = 100     # rolling window for the volatility percentile
    PCT_Q = 0.75         # stand aside when vol is above its 75th percentile
    MIN_HIST = 50        # minimum history needed before the vol filter can fire

    # Deflow IV-richness filter (market-wide proxies; no per-symbol IV in the data)
    RVIV_MIN = 0.6       # block entries when mk_rv_iv (realised / implied) is below this (IV rich)
    VIX_RANK_MAX = 0.95  # block entries when VIX is above this trailing 1-year percentile
    RANK_WINDOW = 252    # trailing trading days for the VIX rank
    RANK_MIN_HIST = 60   # minimum VIX history needed before the rank can be used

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
        self._rank_cache = {}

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
        self._rank_cache = {}
        return self

    def _build_vol(self, data: pd.DataFrame) -> None:
        # Realized vol at date d uses only ret_1 up to d (causal rolling std).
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
        # One market VIX value per date; used causally for the trailing rank.
        g = data[["date", "mk_vix"]].dropna().drop_duplicates("date").sort_values("date")
        self.vix_dates = pd.to_datetime(g["date"]).values
        self.vix_vals = g["mk_vix"].astype(float).values

    def _vix_rank(self, date) -> float:
        # Percentile of the most recent VIX among VIX values strictly before `date`.
        key = np.datetime64(date, "ns")
        if key in self._rank_cache:
            return self._rank_cache[key]
        idx = int(np.searchsorted(self.vix_dates, key, side="left"))
        window = self.vix_vals[max(0, idx - self.RANK_WINDOW):idx]
        window = window[~np.isnan(window)]
        self._rank_cache[key] = float("nan")
        return float("nan")

    def _vix_rank_for(self, date, cur_vix: float) -> float:
        if np.isnan(cur_vix):
            return float("nan")
        key = np.datetime64(date, "ns")
        idx = int(np.searchsorted(self.vix_dates, key, side="left"))
        window = self.vix_vals[max(0, idx - self.RANK_WINDOW):idx]
        window = window[~np.isnan(window)]
        if len(window) < self.RANK_MIN_HIST:
            return float("nan")
        return float((window <= cur_vix).mean())

    def _iv_rich(self, date, vix: float, rviv: float) -> bool:
        # True when implied vol looks rich vs realised (Deflow: avoid buying options then).
        if not np.isnan(rviv) and rviv < self.RVIV_MIN:
            return True
        rank = self._vix_rank_for(date, vix)
        if not np.isnan(rank) and rank > self.VIX_RANK_MAX:
            return True
        return False

    def _stand_aside(self, sym, date) -> bool:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v = hist
        # only use vol observations strictly before the row's date (i.e. up to t-1)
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

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        vix = rows["mk_vix"].to_numpy(dtype=float, na_value=np.nan)
        rviv = rows["mk_rv_iv"].to_numpy(dtype=float, na_value=np.nan)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif self._iv_rich(dates[i], vix[i], rviv[i]):
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
