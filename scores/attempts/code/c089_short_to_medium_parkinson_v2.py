"""Parkinson 5/20-day volatility ratio added to the champion LightGBM feature set (strict filter)."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

PK_COL = "parkinson_vol_ratio_5_20"
PK_C = 4.0 * np.log(2.0)


class Challenger:
    name = "pk_ratio_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "up_threshold": 0.62,
        "down_threshold": 0.38,
        "max_open_positions": 3,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
        )
        self.cols = list(FEATURES) + [PK_COL]
        self.lookup = {}
        self.fitted = False

    @staticmethod
    def _parkinson_ratio(d):
        # Causal rolling Parkinson volatility per symbol; value at a row uses only that row and earlier rows.
        hl = (d["high"] / d["low"]).where(d["low"] > 0)
        term = np.log(hl) ** 2
        order = d.sort_values(["symbol", "date"], kind="mergesort").index
        t = term.loc[order]
        sym = d.loc[order, "symbol"]
        m5 = t.groupby(sym).rolling(5, min_periods=5).mean().reset_index(level=0, drop=True)
        m20 = t.groupby(sym).rolling(20, min_periods=20).mean().reset_index(level=0, drop=True)
        pk5 = np.sqrt(m5 / PK_C)
        pk20 = np.sqrt(m20 / PK_C)
        ratio = pk5 / (pk20 + 1e-6)
        return ratio.reindex(d.index)

    def _frame(self, data):
        d = data.reset_index(drop=True)
        pk = self._parkinson_ratio(d)
        d = d.assign(**{PK_COL: pk.values})
        return d

    def fit(self, data, as_of=None):
        d = self._frame(data)
        self.lookup = dict(zip(zip(d["symbol"], d["date"]), d[PK_COL].values))
        train = d.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[self.cols], train["y"].astype(int))
        self.fitted = True
        return self

    def _X(self, rows):
        X = rows[FEATURES].reset_index(drop=True)
        pk = [self.lookup.get(k, np.nan) for k in zip(rows["symbol"], rows["date"])]
        X[PK_COL] = np.asarray(pk, dtype=float)
        return X[self.cols]

    def predict_proba(self, rows):
        return self.clf.predict_proba(self._X(rows))[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
