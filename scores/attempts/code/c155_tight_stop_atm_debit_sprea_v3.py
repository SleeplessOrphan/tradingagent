"""Challenger: LightGBM forecast with a trailing-volatility percentile feature, paired with
tight-stop ATM debit spreads. Stronger-filter variant: higher thresholds, fewer trades,
confidence-scaled sizing."""
import numpy as np
import pandas as pd

from agent.model import FEATURES, EVENT_FEATURES, Forecast


class Challenger:
    name = "tight_debit_strict"
    version = "v1"
    retrain_every = 21

    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 28,
        "min_dte": 21,
        "max_dte": 35,
        "hold_days": 6,
        "profit_take_pct": 0.40,
        "stop_loss_pct": 0.30,
        "max_debit_to_width": 0.75,
        "max_premium_pct": 0.05,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": True,
        "max_open_positions": 3,
        "max_new_trades_per_day": 1,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        from lightgbm import LGBMClassifier

        # approximation of the champion's trailing-volatility-percentile signal:
        # the row's vol_20 mapped through the empirical CDF of training vol_20 values
        self.base_feats = list(FEATURES) + list(EVENT_FEATURES)
        self.feats = self.base_feats + ["vol_pct"]
        self.vol_sorted = None
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False

    def _vol_pct(self, rows):
        v = pd.to_numeric(rows["vol_20"], errors="coerce").to_numpy(dtype=float)
        out = np.full(len(v), np.nan)
        ok = ~np.isnan(v)
        if ok.any():
            out[ok] = np.searchsorted(self.vol_sorted, v[ok], side="right") / len(self.vol_sorted)
        return out

    def _matrix(self, rows):
        X = rows[self.base_feats].copy()
        X["vol_pct"] = self._vol_pct(rows)
        return X[self.feats]

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        vols = pd.to_numeric(train["vol_20"], errors="coerce").dropna().to_numpy(dtype=float)
        self.vol_sorted = np.sort(vols)
        self.clf.fit(self._matrix(train), train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows):
        return self.clf.predict_proba(self._matrix(rows))[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
