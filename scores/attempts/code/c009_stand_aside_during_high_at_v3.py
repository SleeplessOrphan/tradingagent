"""Challenger: LightGBM plus a stand-aside filter on high-volatility regimes (strong variant).

The data has no high/low prices, so the true range is approximated by |ret_1|
(the close-to-close move). ATR/close is then the 14-day mean of |ret_1|. The
volatility threshold is the rolling 70th percentile over a shorter 126-day window
of past values only, and the current value is never part of its own threshold.
When the current ratio is above the threshold, p_up is set to 0.5, which falls
inside the 0.42-0.58 no-trade band.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

ATR_WINDOW = 14
THR_WINDOW = 126
THR_Q = 0.70
NEUTRAL = 0.5


def _causal_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Stand-aside flags per (symbol, date). Each value uses only rows up to its own date."""
    h = df.sort_values(["symbol", "date"]).copy()
    h["absr"] = h["ret"].abs()
    h["atr"] = h.groupby("symbol")["absr"].transform(
        lambda s: s.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()
    )
    h["thr"] = h.groupby("symbol")["atr"].transform(
        lambda s: s.shift(1).rolling(THR_WINDOW, min_periods=THR_WINDOW // 2).quantile(THR_Q)
    )
    h["flag"] = (h["atr"] > h["thr"]).fillna(False).astype(bool)
    return h[["symbol", "date", "flag"]]


class Challenger:
    name = "atr_standaside_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._raw = None
        self._table = None

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        raw = pd.DataFrame({
            "date": pd.to_datetime(data["date"]).values,
            "symbol": data["symbol"].values,
            "ret": pd.to_numeric(data["ret_1"]).astype(float).values,
        })
        self._raw = raw
        tbl = _causal_flags(raw).drop_duplicates(["symbol", "date"], keep="last")
        self._table = tbl.set_index(["symbol", "date"])["flag"]

        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def _flags(self, rows: pd.DataFrame) -> np.ndarray:
        dates = pd.DatetimeIndex(pd.to_datetime(rows["date"]).values)
        keys = pd.MultiIndex.from_arrays([rows["symbol"].values, dates])
        flags = pd.Series(self._table.reindex(keys).values).fillna(False).astype(bool).values
        missing = ~np.asarray(keys.isin(self._table.index), dtype=bool)
        if missing.any():
            sub = rows[missing]
            sub_dates = pd.to_datetime(sub["date"])
            dmax = sub_dates.max()
            hist = self._raw[self._raw["date"] <= dmax]
            cur = pd.DataFrame({
                "date": sub_dates.values,
                "symbol": sub["symbol"].values,
                "ret": pd.to_numeric(sub["ret_1"]).astype(float).values,
            })
            combined = pd.concat([hist, cur], ignore_index=True)
            combined = combined.drop_duplicates(["symbol", "date"], keep="last")
            tbl = _causal_flags(combined).set_index(["symbol", "date"])["flag"]
            fb_keys = pd.MultiIndex.from_arrays(
                [sub["symbol"].values, pd.DatetimeIndex(sub_dates.values)]
            )
            fb = pd.Series(tbl.reindex(fb_keys).values).fillna(False).astype(bool).values
            flags[missing] = fb
        return flags

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("model not fitted")
        base = self.clf.predict_proba(rows[FEATURES])[:, 1]
        flags = self._flags(rows)
        p = np.where(flags, NEUTRAL, base)
        return np.clip(p, 0.0, 1.0).astype(float)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
