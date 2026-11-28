"""Champion-style LightGBM with volatility stand-aside and RSI exhaustion filter (strong variant)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast

SEED = 7
RSI_HI = 65.0          # lagged RSI above this neutralises bullish call signals
RSI_LO = 35.0          # lagged RSI below this neutralises bearish put signals
VOL_PCT_CAP = 0.90     # champion volatility stand-aside: trailing vol percentile >= cap
VOL_WINDOW = 252
P_CALL = 0.58
P_PUT = 0.42


def _trailing_pct_rank(x):
    x = np.asarray(x, dtype=float)
    last = x[-1]
    if np.isnan(last):
        return np.nan
    hist = x[:-1]
    hist = hist[~np.isnan(hist)]
    if len(hist) == 0:
        return np.nan
    return float(np.mean(hist <= last))


class Challenger:
    name = "rsi_exhaust_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=SEED, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._lookup = None

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self._build_lookup(data)
        self.fitted = True
        return self

    def _build_lookup(self, data: pd.DataFrame) -> None:
        # Causal per-symbol series: lagged RSI (value at previous row) and trailing
        # volatility percentile (window ends at the row itself, uses only past/current closes).
        d = data[["date", "symbol", "rsi_14", "vol_20"]].copy()
        d = d.sort_values(["symbol", "date"], kind="mergesort")
        g = d.groupby("symbol", sort=False)
        d["rsi_lag"] = g["rsi_14"].shift(1)
        d["vol_pct"] = g["vol_20"].transform(
            lambda s: s.rolling(VOL_WINDOW, min_periods=60).apply(_trailing_pct_rank, raw=True)
        )
        lk = d[["date", "symbol", "rsi_lag", "vol_pct"]].drop_duplicates(["date", "symbol"])
        self._lookup = lk.reset_index(drop=True)

    def _extras(self, rows: pd.DataFrame) -> pd.DataFrame:
        key = rows[["date", "symbol"]].reset_index(drop=True)
        return key.merge(self._lookup, on=["date", "symbol"], how="left")

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        ex = self._extras(rows)
        rsi_lag = ex["rsi_lag"].to_numpy(dtype=float)
        vol_pct = ex["vol_pct"].to_numpy(dtype=float)

        # volatility stand-aside (champion behaviour retained)
        stand = np.nan_to_num(vol_pct, nan=0.0) >= VOL_PCT_CAP
        p[stand] = 0.5

        # RSI exhaustion filter on lagged RSI
        rsi_ok = ~np.isnan(rsi_lag)
        call_ex = rsi_ok & (p >= P_CALL) & (rsi_lag > RSI_HI)
        put_ex = rsi_ok & (p <= P_PUT) & (rsi_lag < RSI_LO)
        p[call_ex | put_ex] = 0.5

        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
