import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "dampened_debit_loose"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.52,
        "down_threshold": 0.48,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.035,
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 38,
        "hold_days": 8,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.40,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 3,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LogisticRegression(C=0.1, max_iter=500)
        self.mu = None
        self.sd = None
        self.vol_sorted = None
        self.fitted = False
        self.const = 0.5

    def _matrix(self, rows: pd.DataFrame) -> np.ndarray:
        F = rows[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        X = (F.to_numpy() - self.mu) / self.sd
        vol = rows["vol_20"].astype(float).to_numpy()
        n = len(self.vol_sorted)
        vol_pct = np.searchsorted(self.vol_sorted, np.nan_to_num(vol, nan=0.0)) / max(n, 1)
        vol_pct = np.where(np.isfinite(vol), vol_pct, 0.5)
        X = np.column_stack([X, vol_pct - 0.5])
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        F = train[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        self.mu = F.mean(skipna=True).to_numpy()
        sd = F.std(skipna=True).to_numpy()
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        self.sd = sd
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        vol = train["vol_20"].astype(float).to_numpy()
        vol = vol[np.isfinite(vol)]
        self.vol_sorted = np.sort(vol) if len(vol) else np.array([0.0])
        if len(train) < 500 or train["y"].nunique() < 2:
            self.fitted = False
            return self
        X = self._matrix(train)
        y = train["y"].astype(int).to_numpy()
        self.clf.fit(X, y)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return np.full(len(rows), self.const)
        return self.clf.predict_proba(self._matrix(rows))[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
