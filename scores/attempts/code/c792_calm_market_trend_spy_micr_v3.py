"""Calm-market SPY call overlay (variant C, strongest filter, weekly entries, longer hold).

Base model: the reference LightGBM classifier on FEATURES, unchanged for every symbol except SPY.
SPY overlay: only on strongly calm uptrend days (SPY close > 50-day SMA, 10-day SMA above 50-day SMA,
VIX < 18, daily vol_20 below ~0.16/sqrt(252)) and only on Mondays, SPY's P(up) is floored at 0.65 so the
bullish single-call rule fires. Other SPY days are set to 0.5 (stand aside). Holds 10 days.

Approximations: `strategy` is global, so the 0.75% sizing, ATM strike and 10-day hold apply to every
symbol. The one-SPY-position cap is not enforced by the backtest, only the global max_open_positions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {
        'structure': 'single',
        'direction': 'both',
        'hold_days': 10,
        'stop_loss_pct': 0.5,
        'target_dte': 35,
        'min_dte': 25,
        'max_dte': 50,
        'strike_offset_pct': 0.0,
        'risk_per_trade_pct': 0.0075,
        'max_open_positions': 6,
        'up_threshold': 0.58,
        'down_threshold': 0.42,
    }
    name = "calm_spy_weekly_tight"
    version = "v1"
    retrain_every = 21

    SPY = "SPY"
    FLOOR = 0.65
    VIX_MAX = 18.0
    VOL20_MAX = 0.16 / np.sqrt(252.0)
    WEEKLY_ENTRY = True

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        return self

    def _calm(self, rows: pd.DataFrame) -> np.ndarray:
        gap = rows["gap_sma50"].astype(float).values
        trend = rows["sma10_vs_50"].astype(float).values
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(len(rows), np.nan)
        vol = rows["vol_20"].astype(float).values
        ok = (gap > 0) & (trend > 0) & (vix < self.VIX_MAX) & (vol < self.VOL20_MAX)
        if self.WEEKLY_ENTRY:
            wd = pd.to_datetime(rows["date"]).dt.weekday.values
            ok = ok & (wd == 0)
        return np.asarray(ok, dtype=bool)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        is_spy = (rows["symbol"].values == self.SPY)
        calm = self._calm(rows)
        spy_calm = is_spy & calm
        spy_off = is_spy & ~calm
        p[spy_off] = 0.5
        p[spy_calm] = np.maximum(p[spy_calm], self.FLOOR)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
