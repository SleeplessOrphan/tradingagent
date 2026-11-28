"""Volatility-regime sizing (variant A, medium): LightGBM forecast plus a trailing
volatility percentile. In high-vol regimes the forecast is shrunk toward 0.5, which
lowers size through size_by_confidence and reduces entries."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "volregime_a"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.035,
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 40,
        "hold_days": 8,
        "profit_take_pct": 0.70,
        "stop_loss_pct": 0.55,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.025,
        "size_by_confidence": True,
        "max_open_positions": 6,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    VOL_HIGH = 0.70      # trailing vol percentile above which we are in a high-vol regime
    SHRINK = 0.5         # forecast shrink factor toward 0.5 in high-vol regime
    LOOKBACK = 252       # trailing observations for the vol percentile
    MIN_HIST = 40        # minimum history before the percentile is trusted

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True

        # Per-symbol volatility history, only from rows known by as_of (no future data).
        src = data if as_of is None else data[data["date"] <= as_of]
        src = src[["date", "symbol", "vol_20"]].copy()
        src["date"] = pd.to_datetime(src["date"])
        src = src.sort_values(["symbol", "date"])
        hist = {}
        for sym, g in src.groupby("symbol", sort=False):
            dts = g["date"].values.astype("datetime64[ns]").astype(np.int64)
            vols = g["vol_20"].values.astype(float)
            hist[sym] = (dts, vols)
        self._hist = hist
        return self

    def _vol_pct(self, sym, d, v) -> float:
        h = self._hist.get(sym)
        if h is None or v is None or not np.isfinite(v):
            return 0.5
        dts, vols = h
        t = pd.Timestamp(d).value
        idx = int(np.searchsorted(dts, t, side="left"))  # strictly prior observations only
        win = vols[max(0, idx - self.LOOKBACK):idx]
        win = win[np.isfinite(win)]
        if len(win) < self.MIN_HIST:
            return 0.5
        return float(np.mean(win <= v))

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        pct = np.array([
            self._vol_pct(s, d, v)
            for s, d, v in zip(rows["symbol"], rows["date"], rows["vol_20"])
        ], dtype=float)
        shrink = np.where(pct > self.VOL_HIGH, self.SHRINK, 1.0)
        p = 0.5 + (p - 0.5) * shrink
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
