"""Calibrated OTM credit spreads with balanced exits (variant B: medium filtering, confidence sizing)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, EVENT_FEATURES, Forecast


class Challenger:
    name = "c040_volpct_credit_medium"
    version = "v1"
    retrain_every = 21
    strategy = {
        "structure": "credit",
        "direction": "both",
        "up_threshold": 0.56,
        "down_threshold": 0.44,
        "strike_offset_pct": 0.04,
        "spread_width_pct": 0.03,
        "target_dte": 28,
        "min_dte": 21,
        "max_dte": 35,
        "hold_days": 8,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.50,
        "min_credit_to_width": 0.12,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
    }

    VOL_WINDOW = 252
    MIN_HIST = 40
    FEATS = list(FEATURES) + list(EVENT_FEATURES)

    def __init__(self):
        from lightgbm import LGBMClassifier

        # small, heavily regularised trees; daily returns are mostly noise
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self._pct = {}
        self.fitted = False

    @staticmethod
    def _trailing_pct(v, window, min_hist):
        # percentile of today's vol_20 within its own trailing history (uses only past and today)
        n = len(v)
        out = np.full(n, np.nan)
        for i in range(n):
            if np.isnan(v[i]):
                continue
            lo = max(0, i - window + 1)
            w = v[lo:i + 1]
            w = w[~np.isnan(w)]
            if len(w) >= min_hist:
                out[i] = np.mean(w <= v[i])
        return out

    def _design(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[self.FEATS].copy()
        X["vol_pct"] = [self._pct.get((s, d), np.nan)
                        for s, d in zip(rows["symbol"], rows["date"])]
        return X

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        hist = data[["date", "symbol", "vol_20"]].sort_values(["symbol", "date"]).reset_index(drop=True)
        vol = hist["vol_20"].to_numpy(dtype=float)
        pct = np.full(len(hist), np.nan)
        for _, idx in hist.groupby("symbol").indices.items():
            pct[idx] = self._trailing_pct(vol[idx], self.VOL_WINDOW, self.MIN_HIST)
        self._pct = dict(zip(zip(hist["symbol"].tolist(), hist["date"].tolist()), pct.tolist()))

        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(self._design(train), train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self._design(rows))[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
