"""Challenger: LightGBM on the baseline features plus a trailing volatility percentile,
traded with narrow 1.5-2% debit spreads, stricter 0.60 / 0.40 conviction and tight exits."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

VOL_WINDOW = 252
VOL_MIN = 60


class Challenger:
    name = "narrow_conv_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.015,
        "target_dte": 21,
        "min_dte": 10,
        "max_dte": 40,
        "hold_days": 7,
        "profit_take_pct": 0.5,
        "stop_loss_pct": 0.6,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.025,
        "size_by_confidence": False,
        "max_open_positions": 6,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self._hist = {}

    def _build_hist(self, data):
        h = data[["date", "symbol", "vol_20"]].copy()
        h["date"] = pd.to_datetime(h["date"])
        h["vol_20"] = h["vol_20"].astype(float)
        h = h.sort_values(["symbol", "date"])
        self._hist = {}
        for s, g in h.groupby("symbol", sort=False):
            self._hist[s] = (g["date"].values, g["vol_20"].values)

    def _vol_pct(self, symbol, date, v):
        # percentile of today's vol_20 within the symbol's own past VOL_WINDOW values (strictly before date)
        arr = self._hist.get(symbol)
        if arr is None or not np.isfinite(v):
            return 0.5
        dates, vols = arr
        idx = np.searchsorted(dates, np.datetime64(pd.Timestamp(date)), side="left")
        lo = max(0, idx - VOL_WINDOW + 1)
        w = vols[lo:idx]
        if len(w) < VOL_MIN - 1:
            return 0.5
        return float((np.sum(w <= v) + 1) / (len(w) + 1))

    def _matrix(self, rows):
        base = rows[FEATURES].to_numpy(dtype=float)
        vp = np.array(
            [self._vol_pct(s, d, v) for s, d, v in zip(rows["symbol"], rows["date"], rows["vol_20"])],
            dtype=float,
        )
        return np.column_stack([base, vp])

    def fit(self, data, as_of=None):
        self._build_hist(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = self._matrix(train)
        self.clf.fit(X, train["y"].astype(int).values)
        return self

    def predict_proba(self, rows):
        X = self._matrix(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
