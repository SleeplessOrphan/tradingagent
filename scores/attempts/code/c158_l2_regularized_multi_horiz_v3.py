"""L2-regularised logistic regression on causal volatility and momentum features (weak filtering, more trades)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import Forecast


class Challenger:
    name = "vol_momentum_logit_loose"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.52,
        "down_threshold": 0.48,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.04,
        "target_dte": 30,
        "min_dte": 24,
        "max_dte": 38,
        "hold_days": 6,
        "profit_take_pct": 0.5,
        "stop_loss_pct": 0.5,
        "max_debit_to_width": 0.75,
        "max_premium_pct": 0.05,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 3,
        "daily_loss_stop_pct": 0.03,
    }

    C = 0.3
    FEAT_NAMES = ["vol_pct", "vol_ratio", "park_ratio", "rsi_14", "ret_5", "ret_20",
                  "gap_sma50", "sma10_vs_50"]

    def __init__(self):
        self.clf = LogisticRegression(C=self.C, penalty="l2", solver="lbfgs", max_iter=1000)
        self.fitted = False
        self.vol_sorted = None
        self.mu = None
        self.sd = None

    @staticmethod
    def _raw(df: pd.DataFrame, vol_sorted: np.ndarray) -> np.ndarray:
        vol = df["vol_20"].astype(float).to_numpy()
        n = len(vol_sorted)
        vp = np.searchsorted(vol_sorted, vol, side="right") / max(n, 1)
        hi = df["high"].astype(float).to_numpy()
        lo = df["low"].astype(float).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            hl = np.abs(np.log(hi / lo))
            park = hl / (2.0 * math.sqrt(math.log(2.0)))
            park_ratio = park / (vol + 1e-9)
            X = np.column_stack([
                vp,
                df["vol_ratio"].astype(float).to_numpy(),
                park_ratio,
                df["rsi_14"].astype(float).to_numpy(),
                df["ret_5"].astype(float).to_numpy(),
                df["ret_20"].astype(float).to_numpy(),
                df["gap_sma50"].astype(float).to_numpy(),
                df["sma10_vs_50"].astype(float).to_numpy(),
            ])
        X[~np.isfinite(X)] = np.nan
        return X

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        X = self._raw(df, self.vol_sorted)
        X = (X - self.mu) / self.sd
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(X, -5.0, 5.0)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        vol = train["vol_20"].astype(float).to_numpy()
        vol = np.sort(vol[np.isfinite(vol)])
        self.vol_sorted = vol
        Xr = self._raw(train, self.vol_sorted)
        self.mu = np.nanmean(Xr, axis=0)
        self.sd = np.nanstd(Xr, axis=0)
        self.sd = np.where(self.sd < 1e-9, 1.0, self.sd)
        X = self._transform(train)
        self.clf.fit(X, train["y"].astype(int).to_numpy())
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if len(rows) == 0:
            return np.array([], dtype=float)
        X = self._transform(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
