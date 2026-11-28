import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    name = "deep_otm_credit_mid"
    version = "v1"
    retrain_every = 21
    strategy = {
        "structure": "credit",
        "strike_offset_pct": 0.04,
        "spread_width_pct": 0.035,
        "target_dte": 35,
        "min_dte": 28,
        "max_dte": 42,
        "hold_days": 12,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 1.0,
        "min_credit_to_width": 0.12,
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "risk_per_trade_pct": 0.015,
        "max_open_positions": 6,
        "max_new_trades_per_day": 2,
    }

    VOL_Q = 0.80  # trade filter: no trade when vol_20 is above this training quantile

    def __init__(self):
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=0.1, max_iter=1000, random_state=7)
        self.vol_cut = None
        self.fitted = False

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=FEATURES)
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = train[FEATURES].values.astype(float)
        self.scaler.fit(X)
        self.clf.fit(self.scaler.transform(X), train["y"].astype(int).values)
        self.vol_cut = float(np.quantile(train["vol_20"].values.astype(float), self.VOL_Q))
        self.fitted = True
        return self

    def predict_proba(self, rows):
        if not self.fitted:
            raise ValueError("model not fitted")
        X = np.nan_to_num(rows[FEATURES].values.astype(float))
        p = self.clf.predict_proba(self.scaler.transform(X))[:, 1].astype(float)
        vol = rows["vol_20"].values.astype(float)
        gate = vol > self.vol_cut
        p[gate] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
