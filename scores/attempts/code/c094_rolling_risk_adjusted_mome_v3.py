"""Challenger v1: rolling 10/20-day Sharpe features plus absolute-Sharpe filter and stronger regularisation."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, PRICE_COLUMNS, Forecast

_WINDOWS = (10, 20)
_SEED = 7


def _sharpe_table(df, windows):
    # causal: rolling windows look only backwards within each symbol's history
    d = df[["date", "symbol", "ret_1"]].sort_values(["symbol", "date"], kind="mergesort").copy()
    g = d.groupby("symbol", sort=False)["ret_1"]
    cols = []
    for w in windows:
        mp = max(2, w // 2)
        mu = g.transform(lambda s, w=w, mp=mp: s.rolling(w, min_periods=mp).mean())
        sd = g.transform(lambda s, w=w, mp=mp: s.rolling(w, min_periods=mp).std())
        c = f"rsharpe_{w}"
        d[c] = (mu / sd.replace(0.0, np.nan)).clip(-5.0, 5.0)
        cols.append(c)
        ca = f"abs_rsharpe_{w}"
        d[ca] = d[c].abs()
        cols.append(ca)
    out = d[["date", "symbol"] + cols].drop_duplicates(["date", "symbol"], keep="last")
    return out, cols


class Challenger:
    name = "rsharpe_filter"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=11, max_depth=4,
            min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_lambda=10.0, random_state=_SEED, n_jobs=4, verbose=-1,
        )
        self.fitted = False
        self._tbl = None
        self._cols = []

    def _feature_frame(self, rows):
        if self._tbl is None:
            raise ValueError("model not fitted")
        left = rows[["date", "symbol"]].reset_index(drop=True)
        merged = left.merge(self._tbl, on=["date", "symbol"], how="left")
        X = rows[FEATURES].reset_index(drop=True).copy()
        for c in self._cols:
            X[c] = merged[c].values
        return X

    def fit(self, data, as_of=None):
        tbl, cols = _sharpe_table(data, _WINDOWS)
        self._tbl = tbl
        self._cols = cols
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = self._feature_frame(train)
        self.clf.fit(X, train["y"].astype(int).values)
        self.fitted = True
        return self

    def predict_proba(self, rows):
        X = self._feature_frame(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
