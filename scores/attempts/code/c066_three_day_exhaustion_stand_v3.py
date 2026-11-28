"""Challenger: LightGBM forecast plus a 2-day exhaustion stand-aside filter (stronger setting).

After a run of 2 consecutive same-sign daily returns, a forecast that points in the same
direction (P(up) >= 0.58 after an up run, P(up) <= 0.42 after a down run) is set to 0.5.
The champion's trailing-volatility stand-aside is not reproduced here because its exact
rule is not specified in this file's inputs.
"""
from __future__ import annotations

import bisect

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

_DAY_NS = 86400 * 10**9
_MAX_GAP_NS = 6 * _DAY_NS
_LO = 0.42
_HI = 0.58


class Challenger:
    name = "exhaust_stand_aside_k2"
    version = "v1"
    retrain_every = 21
    run_len = 2

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1, deterministic=True,
        )
        self.fitted = False
        self._dates = {}   # symbol -> sorted list of int64 date stamps
        self._rets = {}    # symbol -> {date stamp: ret_1}

    # ----- return history cache (only dates strictly before a row are ever read) -----
    def _add(self, s, t, r):
        rets = self._rets.get(s)
        if rets is None:
            rets = {}
            self._rets[s] = rets
            self._dates[s] = []
        if t in rets:
            return
        rets[t] = r
        bisect.insort(self._dates[s], t)

    def _ingest(self, df):
        if df is None or len(df) == 0:
            return
        d = pd.to_datetime(df["date"]).values.astype("datetime64[ns]").astype(np.int64)
        syms = df["symbol"].astype(str).values
        rets = df["ret_1"].astype(float).values
        for s, t, r in zip(syms, d, rets):
            self._add(s, int(t), float(r))

    def _streak(self, s, t, r, sign):
        """True if today's and the previous run_len-1 returns all have the given sign."""
        if not (r * sign > 0):
            return False
        dates = self._dates.get(s)
        if not dates:
            return False
        i = bisect.bisect_left(dates, t)  # dates[:i] are strictly before t
        need = self.run_len - 1
        if i < need:
            return False
        rets = self._rets[s]
        nxt = t
        for j in range(1, need + 1):
            d = dates[i - j]
            if nxt - d > _MAX_GAP_NS:
                return False
            if not (rets[d] * sign > 0):
                return False
            nxt = d
        return True

    # ----- public interface -----
    def fit(self, data, as_of=None) -> "Challenger":
        self._ingest(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        self.fitted = False
        if len(train) >= 500 and train["y"].nunique() >= 2:
            self.clf.fit(train[FEATURES], train["y"].astype(int))
            self.fitted = True
        return self

    def predict_proba(self, rows) -> np.ndarray:
        n = len(rows)
        if self.fitted:
            raw = self.clf.predict_proba(rows[FEATURES])[:, 1]
        else:
            raw = np.full(n, 0.5)
        raw = np.clip(np.asarray(raw, dtype=float), 0.0, 1.0)

        syms = rows["symbol"].astype(str).values
        t_ns = pd.to_datetime(rows["date"]).values.astype("datetime64[ns]").astype(np.int64)
        cur = rows["ret_1"].astype(float).values

        out = raw.copy()
        for i in range(n):
            s = syms[i]
            t = int(t_ns[i])
            r = float(cur[i])
            self._add(s, t, r)
            p = raw[i]
            if p >= _HI and self._streak(s, t, r, +1):
                out[i] = 0.5
            elif p <= _LO and self._streak(s, t, r, -1):
                out[i] = 0.5
        return out

    def forecast(self, rows) -> list:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
