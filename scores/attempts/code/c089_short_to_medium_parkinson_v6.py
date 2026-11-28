import math

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "pk_ratio_slow"
    version = "v1"
    retrain_every = 63

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=400, learning_rate=0.02, num_leaves=31, max_depth=5,
            min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._pk = None

    def _pk_table(self, data):
        d = data[["date", "symbol", "high", "low"]].copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values(["symbol", "date"])
        hi = d["high"].astype(float).values
        lo = d["low"].astype(float).values
        ok = (hi > 0) & (lo > 0) & (hi >= lo)
        with np.errstate(divide="ignore", invalid="ignore"):
            hl = np.log(hi / lo)
        d["sq"] = np.where(ok, hl ** 2, np.nan)
        g = d.groupby("symbol", sort=False)["sq"]
        s5 = g.transform(lambda x: x.rolling(5, min_periods=5).sum())
        s20 = g.transform(lambda x: x.rolling(20, min_periods=20).sum())
        c = 1.0 / (4.0 * math.log(2.0))
        v5 = np.sqrt(c * s5 / 5.0)
        v20 = np.sqrt(c * s20 / 20.0)
        d["pk"] = v5 / (v20 + 1e-6)
        d["pk5"] = v5
        d["pk20"] = v20
        return d.set_index(["symbol", "date"])[["pk", "pk5", "pk20"]]

    def _design(self, df):
        key = pd.MultiIndex.from_arrays(
            [df["symbol"].values, pd.to_datetime(df["date"]).values]
        )
        ext = self._pk.reindex(key)
        X = pd.DataFrame({f: df[f].values.astype(float) for f in FEATURES})
        X["pk_ratio"] = ext["pk"].values.astype(float)
        X["pk_5d"] = ext["pk5"].values.astype(float)
        X["pk_20d"] = ext["pk20"].values.astype(float)
        return X

    def fit(self, data, as_of=None):
        self._pk = self._pk_table(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = self._design(train)
        y = train["y"].astype(int).values
        self.clf.fit(X, y)
        self.fitted = True
        return self

    def predict_proba(self, rows):
        X = self._design(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
