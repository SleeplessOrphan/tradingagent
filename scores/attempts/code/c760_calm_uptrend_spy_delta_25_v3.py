"""Calm-uptrend SPY bull put credit spread overlay (stronger filter variant).

Rule-based forecast: SPY is flagged bullish only when it is above both its 50-day and
200-day SMAs and its 20-day realised vol (annualised, pct points) is at or below the
trailing 30th percentile. Strikes sit a little further OTM, the spread is wider, and
only one position is open at a time. Every other row returns the neutral 0.5, so
nothing trades outside that condition.

Limitation: `strategy` is one global dict, so the champion's single-option trades on
QQQ/AAPL/MSFT/NVDA cannot run alongside this credit spread. This file therefore trades
only SPY, and the champion's crash-search skip and stand-aside logic are not reproduced.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import Forecast


class Challenger:
    strategy = {
        'structure': 'credit',
        'direction': 'long_only',
        'strike_offset_pct': 0.03,
        'spread_width_pct': 0.02,
        'target_dte': 35,
        'min_dte': 25,
        'max_dte': 50,
        'hold_days': 15,
        'credit_stop_multiple': 1.5,
        'risk_per_trade_pct': 0.01,
        'max_open_positions': 1,
        'up_threshold': 0.58,
        'down_threshold': 0.42,
        'min_credit_to_width': 0.2,
    }
    name = "calm_up_spy_credit_strong"
    version = "v1"
    retrain_every = 21

    SPY = "SPY"
    VOL_WINDOW = 20
    PCT_WINDOW = 252
    PCT_MIN_HIST = 120
    PCT_Q = 0.30
    USE_SMA200 = True
    P_CALM = 0.8
    P_NEUTRAL = 0.5

    def __init__(self):
        self.calm = {}
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        # Rule-based gate: no training. Flags are built from SPY history only; each flag at
        # date t uses closes and returns up to t, so later rows cannot change earlier flags.
        spy = data[data["symbol"] == self.SPY].sort_values("date")
        self.calm = {}
        if len(spy) > 0:
            dates = pd.to_datetime(spy["date"]).values
            close = spy["close"].astype(float)
            ret1 = spy["ret_1"].astype(float)
            vol = ret1.rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std() * np.sqrt(252.0) * 100.0
            # trailing percentile threshold uses only past vol values (shift excludes today)
            thr = vol.shift(1).rolling(self.PCT_WINDOW, min_periods=self.PCT_MIN_HIST).quantile(self.PCT_Q)
            sma50 = close.rolling(50, min_periods=50).mean()
            trend = close > sma50
            if self.USE_SMA200:
                sma200 = close.rolling(200, min_periods=200).mean()
                trend = trend & (close > sma200)
            calm = (trend & (vol <= thr)).values.astype(bool)
            self.calm = {pd.Timestamp(d): bool(c) for d, c in zip(dates, calm)}
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        out = np.full(len(rows), self.P_NEUTRAL, dtype=float)
        syms = rows["symbol"].values
        dates = pd.to_datetime(rows["date"]).values
        for i in range(len(rows)):
            if syms[i] == self.SPY and self.calm.get(pd.Timestamp(dates[i]), False):
                out[i] = self.P_CALM
        return out

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
