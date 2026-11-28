"""Forecast model with a downside semi-volatility stand-aside filter (strong setting)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


def _rolling_pct(x: np.ndarray, win: int) -> np.ndarray:
    """Causal rolling percentile rank of each value within its trailing window (incl. itself)."""
    s = pd.Series(x, dtype=float)

    def pct_rank(w: np.ndarray) -> float:
        cur = w[-1]
        if np.isnan(cur):
            return np.nan
        valid = w[~np.isnan(w)]
        return float(np.mean(valid <= cur))

    return s.rolling(win, min_periods=win // 2).apply(pct_rank, raw=True).to_numpy()


class Challenger:
    name = "semivol_standaside_strong"
    version = "v1"
    retrain_every = 21
    VOL_Q = 0.70
    SEMI_Q = 0.70
    SEMI_WIN = 20
    PCT_WIN = 252

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.flags: dict = {}
        self.fitted = False

    def _build_flags(self, data: pd.DataFrame) -> dict:
        df = data[["date", "symbol", "ret_1", "vol_20"]].sort_values(["symbol", "date"])
        flags: dict = {}
        for sym, g in df.groupby("symbol", sort=False):
            r = g["ret_1"].to_numpy(dtype=float)
            v = g["vol_20"].to_numpy(dtype=float)
            neg2 = np.minimum(r, 0.0) ** 2
            semi = pd.Series(neg2).rolling(self.SEMI_WIN, min_periods=self.SEMI_WIN).mean().to_numpy()
            vol_pct = _rolling_pct(v, self.PCT_WIN)
            semi_pct = _rolling_pct(semi, self.PCT_WIN)
            for d, vp, sp in zip(g["date"], vol_pct, semi_pct):
                flags[(sym, d)] = bool((vp > self.VOL_Q) or (sp > self.SEMI_Q))
        return flags

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.flags = self._build_flags(data)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float).copy()
        keys = zip(rows["symbol"], rows["date"])
        stand = np.array([self.flags.get(k, False) for k in keys], dtype=bool)
        p[stand] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
