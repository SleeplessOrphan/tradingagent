"""Challenger: LightGBM with a strictly lagged realized-volatility stand-aside filter (strong variant).

Stand aside (p_up = 0.5) when yesterday's 20-day realized volatility exceeds the
expanding 70th percentile of its own history up to yesterday.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "vol_standaside_strong"
    version = "v1"
    retrain_every = 21

    WINDOW = 20
    QUANTILE = 0.7
    MIN_HIST = 60
    NEUTRAL = 0.5

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._flags = None

    def _build_flags(self, data):
        d = data[["date", "symbol", "ret_1"]].copy()
        d = d.sort_values(["symbol", "date"], kind="mergesort")
        sym = d["symbol"]
        ret = d["ret_1"].astype(float)

        # 20-day annualised realised vol of close-to-close returns, causal per symbol
        rv = ret.groupby(sym).transform(
            lambda s: s.rolling(self.WINDOW, min_periods=self.WINDOW).std()
        ) * np.sqrt(252.0)
        # expanding quantile of the vol series (includes only past and current values)
        thr = rv.groupby(sym).transform(
            lambda s: s.expanding(min_periods=self.MIN_HIST).quantile(self.QUANTILE)
        )
        # strictly lag by one day: decision for row t uses vol and threshold known at t-1
        rv_lag = rv.groupby(sym).shift(1)
        thr_lag = thr.groupby(sym).shift(1)
        flag = (rv_lag > thr_lag).fillna(False).astype(bool)

        return pd.DataFrame({
            "date": d["date"].to_numpy(),
            "symbol": d["symbol"].to_numpy(),
            "flag": flag.to_numpy(),
        }).drop_duplicates(subset=["date", "symbol"])

    def fit(self, data, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self._flags = self._build_flags(data)
        self.fitted = True
        return self

    def predict_proba(self, rows) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        if self._flags is None:
            return np.clip(p, 0.0, 1.0)
        key = pd.DataFrame({
            "date": rows["date"].to_numpy(),
            "symbol": rows["symbol"].to_numpy(),
        })
        m = key.merge(self._flags, on=["date", "symbol"], how="left")
        flag = m["flag"].fillna(False).astype(bool).to_numpy()
        p = np.where(flag, self.NEUTRAL, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
