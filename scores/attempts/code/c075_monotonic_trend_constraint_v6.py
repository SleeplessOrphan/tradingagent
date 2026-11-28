import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "mono_strong"
    version = "v1"
    retrain_every = 21
    # strong: adds short-term reversal (ret_1 decreasing) and constrains every
    # directional and stretch feature; volatility features stay unconstrained
    _cons = {
        "ret_1": -1,
        "ret_5": 1,
        "ret_20": 1,
        "rsi_14": 1,
        "sma10_vs_50": 1,
        "gap_sma10": -1,
        "gap_sma50": -1,
    }

    def __init__(self):
        self.clf = None
        self.fitted = False

    def _make_clf(self):
        mono = [int(self._cons.get(f, 0)) for f in FEATURES]
        return LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
            monotone_constraints=mono,
        )

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf = self._make_clf()
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows):
        p = self.clf.predict_proba(rows[FEATURES])[:, 1]
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
