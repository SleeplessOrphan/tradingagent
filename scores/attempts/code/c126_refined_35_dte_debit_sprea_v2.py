import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "c041_dbt35_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 35,
        "min_dte": 28,
        "max_dte": 42,
        "hold_days": 8,
        "profit_take_pct": 0.70,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 4,
        "max_new_trades_per_day": 1,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.vol_ref = None
        self.fitted = False

    def _x(self, rows):
        X = rows[FEATURES].astype(float).reset_index(drop=True).copy()
        v = rows["vol_20"].to_numpy(dtype=float)
        ref = self.vol_ref
        pct = np.searchsorted(ref, v, side="right") / max(len(ref), 1)
        pct = np.where(np.isnan(v), 0.5, pct)
        X["vol_pct"] = pct
        return X

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
            train = train[train["date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.vol_ref = np.sort(train["vol_20"].dropna().to_numpy(dtype=float))
        X = self._x(train)
        self.clf.fit(X, train["y"].astype(int).to_numpy())
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = self._x(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
