"""Challenger: champion v12 plus a stricter put branch centred on the model's base rate.

Variant C (stronger filtering): p_mean is the global training-set mean prediction. A put is only bought when
raw p_up < 0.5, the centred probability p_up - (p_mean - 0.5) < 0.455, the vol filter allows trading, the
symbol is not SPY, AND the symbol is not in a trailing 60-day uptrend (return up to t-1 <= 0), so puts are
reserved for pullbacks. The signal is p = 0.40 (below default down_threshold 0.42). Other raw p < 0.5 are
neutralised. Call logic unchanged."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.021, 'max_open_positions': 6}
    name = "vol_recover_put_center455_downtrend"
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
    PUT_CENTERED_THR = 0.455
    PUT_SIGNAL = 0.40

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.p_mean = 0.5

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

    def _locate(self, sym, date):
        hist = self.vol_hist.get(sym)
        if hist is None:
            return None, -1
        idx = int(np.searchsorted(hist[0], date, side="left"))
        return hist, idx

    def _stand_aside(self, sym, date) -> bool:
        hist, idx = self._locate(sym, date)
        if hist is None:
            return False
        d, v, close = hist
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

    def _in_uptrend(self, sym, date) -> bool:
        hist, idx = self._locate(sym, date)
        if hist is None or idx <= self.RET_WINDOW:
            return True  # unknown trend: do not short
        return self._recovering(hist[2], idx)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        raw = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        p = raw.copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        shift = self.p_mean - 0.5
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif raw[i] >= 0.5:
                if not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                    p[i] = 0.5
            else:
                if raw[i] - shift < self.PUT_CENTERED_THR and not self._in_uptrend(syms[i], dates[i]):
                    p[i] = self.PUT_SIGNAL
                else:
                    p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
