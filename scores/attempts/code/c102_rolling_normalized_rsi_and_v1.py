"""Champion LightGBM with RSI and 5-vs-20-day momentum-ratio features (base settings)."""
import numpy as np
import pandas as pd

from agent.model import FEATURES, PRICE_COLUMNS, Forecast
from lightgbm import LGBMClassifier


class Challenger:
    name = "rsi_mom_base"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1, deterministic=True,
        )
        self._mom = None
        self.fitted = False

    @staticmethod
    def _mom_long(df):
        # causal: pct_change(k) at date t uses only closes at or before t
        d = df[["date", "symbol", "close"]].sort_values(["symbol", "date"])
        g = d.groupby("symbol")["close"]
        mom = g.pct_change(5) - g.pct_change(20)
        return pd.DataFrame({
            "date": d["date"].values,
            "symbol": d["symbol"].values,
            "mom_ratio": mom.values,
        })

    def _cols(self):
        return list(FEATURES) + ["mom_ratio"]

    def _design(self, rows):
        r = rows[["date", "symbol"]].merge(self._mom, on=["date", "symbol"], how="left")
        X = pd.DataFrame({c: rows[c].values for c in FEATURES})
        X["mom_ratio"] = r["mom_ratio"].values
        return X[self._cols()]

    def fit(self, data, as_of=None):
        self._mom = self._mom_long(data)
        full = data.merge(self._mom, on=["date", "symbol"], how="left")
        train = full.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[self._cols()], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows):
        X = self._design(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
