"""Volatility regime stand-aside filter (strong): LightGBM base, p_up set to 0.5 when 20d vol
exceeds its trailing 126-day 70th percentile (shorter, stricter lookback)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "vol_regime_standaside_strong"
    version = "v1"
    retrain_every = 21

    WINDOW = 126
    MIN_PERIODS = 63
    Q = 0.70
    STAND_ASIDE_P = 0.5
    SEED = 7

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._lookup = {}
        self._last = {}

    def _build(self, data: pd.DataFrame) -> None:
        # Causal trailing quantile of vol_20 per symbol: value at date t uses only dates <= t.
        d = data[["date", "symbol", "vol_20"]].copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values(["symbol", "date"], kind="mergesort")
        lookup = {}
        last = {}
        for sym, g in d.groupby("symbol", sort=False):
            vol = g["vol_20"].astype(float)
            thr = vol.rolling(self.WINDOW, min_periods=self.MIN_PERIODS).quantile(self.Q)
            for dt, v, t in zip(g["date"].tolist(), vol.tolist(), thr.tolist()):
                lookup[(sym, dt)] = (v, t)
            valid = thr.dropna()
            last[sym] = float(valid.iloc[-1]) if len(valid) else float("nan")
        self._lookup = lookup
        self._last = last

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        labeled = data.dropna(subset=["y"])
        train = labeled if as_of is None else labeled[labeled["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=1, verbose=-1,
        )
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self._build(data)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        base = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float)
        out = base.copy()
        vols = rows["vol_20"].to_numpy(dtype=float)
        dates = pd.to_datetime(rows["date"]).tolist()
        syms = rows["symbol"].tolist()
        for i, (s, dt) in enumerate(zip(syms, dates)):
            key = (s, dt)
            if key in self._lookup:
                v, t = self._lookup[key]
            else:
                v = float(vols[i])
                t = self._last.get(s, float("nan"))
            if np.isfinite(v) and np.isfinite(t) and v > t:
                out[i] = self.STAND_ASIDE_P
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
