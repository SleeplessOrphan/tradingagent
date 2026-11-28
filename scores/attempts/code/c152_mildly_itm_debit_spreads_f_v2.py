import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "itm_debit_loose"
    version = "v1"
    retrain_every = 21
    strategy = {
        "strike_offset_pct": -0.005,
        "spread_width_pct": 0.03,
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "direction": "both",
        "structure": "debit",
        "target_dte": 30,
        "min_dte": 24,
        "max_dte": 36,
        "hold_days": 8,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.55,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 3,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.prior = 0.5
        self.const = None
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        self.prior = float(train["y"].mean()) if len(train) else 0.5
        if len(train) < 500 or train["y"].nunique() < 2:
            self.const = self.prior
            self.fitted = False
            return self
        self.const = None
        self.clf.fit(train[FEATURES].values, train["y"].astype(int).values)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        if self.const is not None or not self.fitted:
            p = np.full(n, self.prior if self.const is None else self.const, dtype=float)
        else:
            p = self.clf.predict_proba(rows[FEATURES].values)[:, 1]
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
