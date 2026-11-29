"""Challenger: base-rate centred directional hurdle (strong filter, hurdle 0.04) on the vol-filtered single-option champion."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023, 'up_threshold': 0.539, 'down_threshold': 0.461}
    name = "basrate_hurdle_strong"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20      # realized vol window (trading days)
    PCT_WINDOW = 100     # rolling window for the volatility percentile
    PCT_Q = 0.75         # stand aside when vol is above its 75th percentile
    MIN_HIST = 50        # minimum history needed before the filter can fire
    MEAN_WINDOW = 60     # trading days in the rolling base-rate mean of P(up)
    MIN_MEAN_OBS = 20    # minimum past forecasts before the hurdle is applied
    CAL_LOOKBACK = 120   # calendar days of history loaded for the rolling mean
    HURDLE = 0.04        # deviation from the symbol's base rate needed to trigger

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self._hist = None

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        self._build_vol(data)
        h = data[["date", "symbol"] + FEATURES].copy()
        h["date"] = pd.to_datetime(h["date"])
        self._hist = h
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

    def _rolling_means(self, dates, syms) -> np.ndarray:
        # Causal rolling mean of the model's P(up) per symbol over the MEAN_WINDOW
        # trading days strictly before each row's date (history rows come only from
        # the stored feature table, filtered to dates before the prediction date).
        n = len(dates)
        out = np.full(n, np.nan)
        if self._hist is None or n == 0:
            return out
        dmin = pd.Timestamp(dates.min()) - pd.Timedelta(days=self.CAL_LOOKBACK)
        dmax = pd.Timestamp(dates.max())
        h = self._hist
        mask = (h["date"] >= dmin) & (h["date"] < dmax) & h["symbol"].isin(set(syms))
        sub = h.loc[mask]
        if sub.empty:
            return out
        p_hist = self.clf.predict_proba(sub[FEATURES])[:, 1].astype(float)
        sub = pd.DataFrame({
            "date": sub["date"].values,
            "symbol": sub["symbol"].values,
            "p": p_hist,
        })
        sub = sub.sort_values(["symbol", "date"], kind="mergesort")
        groups = {}
        for sym, g in sub.groupby("symbol", sort=False):
            d_arr = g["date"].values
            cs = np.concatenate([[0.0], np.cumsum(g["p"].values)])
            groups[sym] = (d_arr, cs)
        for i in range(n):
            grp = groups.get(syms[i])
            if grp is None:
                continue
            d_arr, cs = grp
            idx = int(np.searchsorted(d_arr, dates[i], side="left"))
            lo = max(0, idx - self.MEAN_WINDOW)
            cnt = idx - lo
            if cnt >= self.MIN_MEAN_OBS:
                out[i] = (cs[idx] - cs[lo]) / cnt
        return out

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        pm = self._rolling_means(dates, syms)
        # Demeaned signal: 0.5 + (P(up) - base rate). Stand-aside and SPY stay neutral at 0.5.
        out = np.full(len(p), 0.5)
        for i in range(len(p)):
            if syms[i] == "SPY" or np.isnan(pm[i]) or self._stand_aside(syms[i], dates[i]):
                continue
            out[i] = 0.5 + (p[i] - pm[i])
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
