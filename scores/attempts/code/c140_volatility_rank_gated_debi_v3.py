"""Volatility-rank gated debit spreads (variant C, weaker filter, longer memory).

Base forecast: small regularised LightGBM on the standard features.
Trade filter: new entries are suppressed (p_up set to 0.5, inside the no-trade
band) when current 20-day realised vol ranks above 0.92 of its trailing
120-day distribution. Only the most extreme vol regimes are blocked, with a
longer lookback so the rank is less sensitive to recent spikes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "c041_vr92_debit"
    version = "v1"
    retrain_every = 21
    strategy = {
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.035,
        "target_dte": 32,
        "min_dte": 26,
        "max_dte": 40,
        "hold_days": 8,
        "up_threshold": 0.58,
        "down_threshold": 0.42,
        "direction": "both",
        "profit_take_pct": 0.65,
        "stop_loss_pct": 0.50,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
    }

    VOL_LOOKBACK = 120
    VOL_BLOCK = 0.92
    MIN_HIST = 20

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=4, verbose=-1,
        )
        self.hist = {}
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))

        # per-symbol history of 20d vol, used only for dates strictly before a row's date
        h = data[["date", "symbol", "vol_20"]].dropna(subset=["vol_20"])
        self.hist = {}
        for sym, g in h.groupby("symbol", sort=False):
            g = g.sort_values("date")
            d = pd.to_datetime(g["date"]).values.astype("datetime64[ns]")
            v = g["vol_20"].to_numpy(dtype=float)
            self.hist[sym] = (d, v)
        self.fitted = True
        return self

    def _vol_rank(self, rows: pd.DataFrame) -> np.ndarray:
        dates = pd.to_datetime(rows["date"]).values.astype("datetime64[ns]")
        syms = rows["symbol"].values
        cur = rows["vol_20"].to_numpy(dtype=float)
        out = np.full(len(rows), np.nan)
        for i in range(len(rows)):
            v = cur[i]
            if not np.isfinite(v):
                continue
            h = self.hist.get(syms[i])
            if h is None:
                continue
            hd, hv = h
            idx = int(np.searchsorted(hd, dates[i], side="left"))  # strictly earlier dates only
            lo = max(0, idx - (self.VOL_LOOKBACK - 1))
            window = hv[lo:idx]
            if len(window) + 1 < self.MIN_HIST:
                continue
            out[i] = float(np.mean(window <= v))
        return out

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        if self.fitted:
            rank = self._vol_rank(rows)
            block = np.isfinite(rank) & (rank > self.VOL_BLOCK)
            p = np.where(block, 0.5, p)  # 0.5 sits in the no-trade band
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
