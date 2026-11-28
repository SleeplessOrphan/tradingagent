"""Champion LightGBM forecast with a trailing-volatility regime gate on entry conviction.

In high-volatility regimes (20d vol above the 60th percentile of its prior 120 days),
P(up) is shrunk toward 0.5 so that only signals at the 0.58/0.42 conviction level
pass the 0.54/0.46 entry threshold. In calm regimes, the raw probability is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "vol_gate_mid"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.54,
        "down_threshold": 0.46,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 40,
        "hold_days": 8,
        "profit_take_pct": 0.45,
        "stop_loss_pct": 0.40,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    # regime gate settings
    _base_up = 0.54      # entry threshold in calm regimes (also strategy up_threshold)
    _high_up = 0.58      # effective entry threshold in high-vol regimes
    _pct = 60.0          # percentile of prior vol history that defines high-vol
    _lookback = 120      # trading days of prior vol history
    _min_hist = 60       # minimum prior observations before the gate can fire

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
        )
        self.fitted = False
        self._hist = {}

    def _store(self, frame: pd.DataFrame, replace: bool) -> None:
        h = frame[["date", "symbol", "vol_20"]].dropna(subset=["vol_20"]).copy()
        if h.empty:
            return
        h["date"] = pd.to_datetime(h["date"])
        for sym, g in h.groupby("symbol"):
            new = pd.Series(g["vol_20"].values.astype(float), index=g["date"].values)
            if replace or sym not in self._hist:
                s = new
            else:
                s = pd.concat([self._hist[sym], new])
            s = s[~s.index.duplicated(keep="last")].sort_index()
            self._hist[sym] = s

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        # volatility history is causal (each value uses prices up to its own date);
        # it is only ever read for dates strictly before the row being predicted
        self._store(data, replace=True)
        return self

    def _regime_high(self, rows: pd.DataFrame) -> np.ndarray:
        flags = np.zeros(len(rows), dtype=bool)
        dates = pd.to_datetime(rows["date"]).values
        vols = rows["vol_20"].values.astype(float)
        for i, (sym, d, v) in enumerate(zip(rows["symbol"].values, dates, vols)):
            if not np.isfinite(v):
                continue
            s = self._hist.get(sym)
            if s is None:
                continue
            prior = s[s.index < d].values[-self._lookback:]
            if len(prior) < self._min_hist:
                continue
            thr = np.percentile(prior, self._pct)
            flags[i] = v > thr
        return flags

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        high = self._regime_high(rows)
        # shrink deviation from 0.5 so that the calm-regime threshold (base_up)
        # corresponds to the high-regime threshold (high_up) on the raw probability
        k = (self._base_up - 0.5) / (self._high_up - 0.5)
        p = np.where(high, 0.5 + (p - 0.5) * k, p)
        # remember today's vols for future prior-window lookups
        self._store(rows, replace=False)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
