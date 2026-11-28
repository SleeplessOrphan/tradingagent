import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "c041_pt50_hold7"
    version = "v1"
    retrain_every = 21
    strategy = {
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 30,
        "min_dte": 24,
        "max_dte": 38,
        "hold_days": 7,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.45,
        "max_debit_to_width": 0.75,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1, deterministic=True,
            force_row_wise=True,
        )
        self._vol_sorted = None
        self.fitted = False

    def _design(self, rows):
        X = rows[FEATURES].copy().reset_index(drop=True)
        v = X["vol_20"].astype(float).fillna(np.nan).values
        n = len(self._vol_sorted)
        pct = np.searchsorted(self._vol_sorted, v, side="right") / max(n, 1)
        pct = np.where(np.isnan(v), 0.5, pct)
        X["volpct"] = pct
        return X

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        vol = train["vol_20"].astype(float).dropna().values
        self._vol_sorted = np.sort(vol) if len(vol) else np.array([0.0])
        X = self._design(train)
        self.clf.fit(X, train["y"].astype(int).values)
        self.fitted = True
        return self

    def predict_proba(self, rows):
        X = self._design(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
