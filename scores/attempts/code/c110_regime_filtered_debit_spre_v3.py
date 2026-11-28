"""Challenger: LightGBM forecast with a strict lagged SMA50 regime filter on both market and symbol
(strong filter, spec strategy).

Filter: a bullish (call debit) spread requires the cross-sectional market close on the previous trading
day to be more than 0.5% above its 50-day SMA AND the symbol's own previous-day close to be above its
SMA50. A bearish (put debit) spread requires the market to be more than 0.5% below SMA50 AND the symbol
to be below its SMA50. Misaligned signals are pushed to the midpoint probability. Only history strictly
before the predicted date is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "regime_filter_strong"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.53,
        "down_threshold": 0.47,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 30,
        "min_dte": 25,
        "max_dte": 35,
        "hold_days": 7,
        "profit_take_pct": 0.5,
        "stop_loss_pct": 0.5,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.025,
        "size_by_confidence": False,
        "max_open_positions": 6,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    # strong filter: market must be clearly on the trend side, and so must the symbol
    BULL_MARGIN = 0.005
    BEAR_MARGIN = -0.005
    SYMBOL_FILTER = True
    SEED = 7

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._dates = None
        self._mkt = None
        self._sym = None

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True

        # history for the lagged regime filter; only dates strictly before a row are ever read
        hist = data[["date", "symbol", "gap_sma50"]].copy()
        hist["date"] = pd.to_datetime(hist["date"])
        hist = hist.drop_duplicates(subset=["date", "symbol"], keep="last")
        piv = hist.pivot(index="date", columns="symbol", values="gap_sma50").sort_index()
        self._sym = piv
        self._dates = piv.index.values.astype("datetime64[ns]")
        self._mkt = piv.median(axis=1, skipna=True).to_numpy(dtype=float)
        return self

    def _regime_ok(self, rows):
        t = pd.to_datetime(rows["date"]).to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(self._dates, t, side="left") - 1  # last date strictly before t
        valid = pos >= 0
        pos_c = np.clip(pos, 0, len(self._dates) - 1)
        mkt = np.where(valid, self._mkt[pos_c], np.nan)
        bull_ok = mkt > self.BULL_MARGIN
        bear_ok = mkt < self.BEAR_MARGIN
        if self.SYMBOL_FILTER:
            cols = self._sym.columns.get_indexer(rows["symbol"].to_numpy())
            cols_c = np.clip(cols, 0, self._sym.shape[1] - 1)
            sym = self._sym.to_numpy(dtype=float)[pos_c, cols_c]
            sym = np.where(valid & (cols >= 0), sym, np.nan)
            bull_ok = bull_ok & (sym > 0)
            bear_ok = bear_ok & (sym < 0)
        return bull_ok, bear_ok

    def predict_proba(self, rows):
        if not self.fitted or self._sym is None:
            raise ValueError("model not fitted")
        p = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float)
        bull_ok, bear_ok = self._regime_ok(rows)
        up = self.strategy["up_threshold"]
        dn = self.strategy["down_threshold"]
        mid = 0.5 * (up + dn)
        bull = p >= up
        bear = p <= dn
        blocked = (bull & ~bull_ok) | (bear & ~bear_ok)
        p = np.where(blocked, mid, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
