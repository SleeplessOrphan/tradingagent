import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "debit_cap_volpct_strong"
    version = "v3c"
    retrain_every = 21
    strategy = {
        "structure": "debit",
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 40,
        "spread_width_pct": 0.04,
        "strike_offset_pct": 0.0,
        "max_debit_to_width": 0.42,
        "hold_days": 9,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.50,
        "risk_per_trade_pct": 0.02,
        "max_open_positions": 6,
        "max_new_trades_per_day": 2,
        "up_threshold": 0.58,
        "down_threshold": 0.42,
    }

    def __init__(self):
        self.clf = None
        self.vol_ref = None
        self.fitted = False

    def _matrix(self, df):
        X = df[FEATURES].astype(float).to_numpy()
        v = df["vol_20"].to_numpy(dtype=float)
        if self.vol_ref is None or len(self.vol_ref) == 0:
            pct = np.full(len(v), np.nan)
        else:
            pct = np.searchsorted(self.vol_ref, v, side="right") / float(len(self.vol_ref))
        return np.column_stack([X, pct])

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=["vol_20"])
        self.fitted = False
        self.clf = None
        if len(train) < 500 or train["y"].nunique() < 2:
            self.vol_ref = None
            return self
        self.vol_ref = np.sort(train["vol_20"].to_numpy(dtype=float))
        X = self._matrix(train)
        y = train["y"].astype(int).to_numpy()
        self.clf = LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=10.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.clf.fit(X, y)
        self.fitted = True
        return self

    def predict_proba(self, rows):
        n = len(rows)
        if self.clf is None:
            return np.full(n, 0.5)
        X = self._matrix(rows)
        p = self.clf.predict_proba(X)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
