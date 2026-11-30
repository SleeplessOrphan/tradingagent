"""Challenger: champion v12 plus a put branch centred on each symbol's trailing base rate.

Variant B (per-symbol centring): p_mean is computed per symbol as the mean in-sample predicted P(up) over that
symbol's last 60 training rows (label known by as_of), falling back to the global training mean. When raw
p_up < 0.5 and p_up - (p_mean_sym - 0.5) < 0.465 (vol filter allows trading, not SPY), emit p = 0.40 so a
single 2% OTM put is bought. Other raw p < 0.5 are neutralised. Call logic unchanged."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.021, 'max_open_positions': 6}
    name = "vol_recover_put_center_sym60"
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
    PUT_CENTERED_THR = 0.465
    PUT_SIGNAL = 0.40
    MEAN_WINDOW = 60

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.p_mean = 0.5
        self.p_mean_sym = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        p_tr = self.clf.predict_proba(train[FEATURES])[:, 1].astype(float)
        self.p_mean = float(np.mean(p_tr)) if len(p_tr) else 0.5
        tmp = pd.DataFrame({"symbol": train["symbol"].values,
                            "date": pd.to_datetime(train["date"]).values, "p": p_tr})
        tmp = tmp.sort_values(["symbol", "date"], kind="mergesort")
        self.p_mean_sym = {}
        for sym, g in tmp.groupby("symbol"):
            tail = g["p"].values[-self.MEAN_WINDOW:]
            if len(tail) >= 20:
                self.p_mean_sym[sym] = float(np.mean(tail))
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
        raw = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        p = raw.copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif raw[i] >= 0.5:
                if not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                    p[i] = 0.5
            else:
                shift = self.p_mean_sym.get(syms[i], self.p_mean) - 0.5
                if raw[i] - shift < self.PUT_CENTERED_THR:
                    p[i] = self.PUT_SIGNAL
                else:
                    p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
