import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "volpct_debit_mid_dte_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.58,
        "down_threshold": 0.42,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.035,
        "target_dte": 35,
        "min_dte": 28,
        "max_dte": 42,
        "hold_days": 7,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.40,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": False,
        "max_open_positions": 4,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LogisticRegression(C=0.2, max_iter=1000, random_state=7)
        self.mu = None
        self.sd = None
        self.fitted = False

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        X = frame[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        Z = (X.values - self.mu) / self.sd
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        X = train[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        ok = X.notna().all(axis=1)
        X = X[ok]
        y = train.loc[ok, "y"].astype(int)
        if len(X) < 500 or y.nunique() < 2:
            raise ValueError("not enough training data")
        self.mu = X.mean().values
        sd = X.std().values
        sd[sd == 0] = 1.0
        self.sd = sd
        self.clf.fit((X.values - self.mu) / self.sd, y.values)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        Z = self._design(rows)
        p = self.clf.predict_proba(Z)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
