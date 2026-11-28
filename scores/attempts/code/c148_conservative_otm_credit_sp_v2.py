"""Challenger: logistic model with a trailing-volatility percentile feature, traded as OTM credit spreads (stronger filtering)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    name = "credit_otm_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "structure": "credit",
        "strike_offset_pct": 0.03,
        "spread_width_pct": 0.03,
        "target_dte": 28,
        "min_dte": 22,
        "max_dte": 35,
        "hold_days": 7,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.50,
        "min_credit_to_width": 0.20,
        "risk_per_trade_pct": 0.015,
        "max_open_positions": 4,
        "max_new_trades_per_day": 2,
        "up_threshold": 0.56,
        "down_threshold": 0.44,
    }

    def __init__(self):
        self.clf = LogisticRegression(C=0.1, max_iter=1000)
        self.mu = None
        self.sd = None
        self.vol_ref = None
        self.fitted = False

    def _X(self, rows):
        X = rows[FEATURES].to_numpy(dtype=float)
        X = (X - self.mu) / self.sd
        vol = rows["vol_20"].to_numpy(dtype=float)
        pct = np.searchsorted(self.vol_ref, vol, side="right") / len(self.vol_ref)
        pct = np.where(np.isnan(vol), 0.5, pct)
        X = np.column_stack([X, 2.0 * (pct - 0.5), 2.0 * (pct - 0.5) ** 2])
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.dropna(subset=list(FEATURES))
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        Xf = train[FEATURES].to_numpy(dtype=float)
        self.mu = Xf.mean(axis=0)
        sd = Xf.std(axis=0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        self.vol_ref = np.sort(train["vol_20"].to_numpy(dtype=float))
        self.clf.fit(self._X(train), train["y"].astype(int).to_numpy())
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), 0.5)
        p = self.clf.predict_proba(self._X(rows))[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
