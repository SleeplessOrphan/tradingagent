"""Challenger: champion (LightGBM + trailing-vol stand-aside, OTM single calls, risk 2.3%)
plus a strong IV-vs-realised-vol entry gate: block new entries when VIX is at or above 20d realised vol
(no variance-risk-premium edge) or VIX is above the 50th percentile of its trailing year."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "deflow_iv_strong"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20      # realized vol window (trading days)
    PCT_WINDOW = 100     # rolling window for the volatility percentile
    PCT_Q = 0.75         # stand aside when vol is above its 75th percentile
    MIN_HIST = 50        # minimum history needed before the trend filter can fire
    RANK_WINDOW = 252    # window for VIX rank (IV rank proxy)
    RANK_MIN = 60        # minimum VIX history before the rank test applies
    GAP_MAX = 0.0        # max allowed (VIX - 20d realised vol) in vol points
    RANK_MAX = 0.5       # max allowed VIX percentile

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.vix_dates = None
        self.vix_vals = None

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
        v = data[["date", "mk_vix"]].dropna().drop_duplicates("date").sort_values("date")
        self.vix_dates = pd.to_datetime(v["date"]).values
        self.vix_vals = v["mk_vix"].astype(float).values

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

    def _iv_ok(self, sym, date) -> bool:
        # Entry gate: VIX (IV proxy) must not be too far above the underlying's 20d realised vol,
        # and VIX must not be at an extreme rank versus its trailing year. Uses only data up to date.
        if self.vix_dates is None or len(self.vix_dates) == 0:
            return True
        idx = int(np.searchsorted(self.vix_dates, date, side="right"))
        if idx < 1:
            return True
        vix = self.vix_vals[idx - 1]
        if np.isnan(vix):
            return True
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v = hist
        j = int(np.searchsorted(d, date, side="right"))
        if j < 1 or np.isnan(v[j - 1]):
            return False
        rv = float(v[j - 1]) * np.sqrt(252.0) * 100.0
        if (vix - rv) > self.GAP_MAX:
            return False
        window = self.vix_vals[max(0, idx - self.RANK_WINDOW):idx]
        if len(window) >= self.RANK_MIN:
            rank = float(np.mean(window <= vix))
            if rank > self.RANK_MAX:
                return False
        return True

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif not self._iv_ok(syms[i], dates[i]):
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
