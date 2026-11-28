"""Champion-style debit spread challenger with a 20-day SMA trend filter on entries (stronger filtering)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import Forecast
from agent.models.lgbm import LightGBMModel


class Challenger:
    name = "trend_sma20_strong"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 30,
        "min_dte": 22,
        "max_dte": 38,
        "hold_days": 7,
        "profit_take_pct": 0.50,
        "stop_loss_pct": 0.45,
        "max_debit_to_width": 0.75,
        "max_premium_pct": 0.05,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    sma_window = 20
    band = 0.01  # price must sit at least 1% beyond the SMA20 to count as trend-confirmed

    def __init__(self):
        self.base = LightGBMModel()
        self._hist = {}

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        self.base.fit(data, as_of=as_of)
        # close history per symbol; only ever read at prediction time with date <= row date
        hist = {}
        sub = data[["date", "symbol", "close"]]
        for sym, g in sub.groupby("symbol", sort=False):
            g = g.sort_values("date")
            hist[sym] = (
                pd.to_datetime(g["date"]).to_numpy(),
                g["close"].to_numpy(dtype=float),
            )
        self._hist = hist
        return self

    def _sma(self, symbol, date):
        entry = self._hist.get(symbol)
        if entry is None:
            return np.nan
        dates, closes = entry
        idx = int(np.searchsorted(dates, pd.Timestamp(date).to_datetime64(), side="right"))
        if idx < self.sma_window:
            return np.nan
        return float(closes[idx - self.sma_window:idx].mean())

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = np.asarray(self.base.predict_proba(rows), dtype=float).copy()
        up_thr = float(self.strategy["up_threshold"])
        dn_thr = float(self.strategy["down_threshold"])
        closes = rows["close"].to_numpy(dtype=float)
        symbols = rows["symbol"].to_numpy()
        dates = rows["date"].to_numpy()
        for i in range(len(p)):
            sma = self._sma(symbols[i], dates[i])
            if not np.isfinite(sma) or not np.isfinite(closes[i]):
                p[i] = 0.5
                continue
            if p[i] >= up_thr:
                if not (closes[i] > sma * (1.0 + self.band)):
                    p[i] = 0.5
            elif p[i] <= dn_thr:
                if not (closes[i] < sma * (1.0 - self.band)):
                    p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
