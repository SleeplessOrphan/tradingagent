import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "c040_volpct_strict"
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
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 38,
        "hold_days": 8,
        "profit_take_pct": 0.60,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 3,
        "max_new_trades_per_day": 1,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.cols = list(FEATURES) + ["vol_pct"]
        self.vol_ref = None
        self.fitted = False

    def _vol_pct(self, vals):
        vals = np.asarray(vals, dtype=float)
        out = np.full(vals.shape, np.nan)
        ok = ~np.isnan(vals)
        if self.vol_ref is not None and len(self.vol_ref) > 0:
            out[ok] = np.searchsorted(self.vol_ref, vals[ok], side="right") / len(self.vol_ref)
        return out

    def _X(self, df):
        X = df[list(FEATURES)].astype(float).copy()
        X["vol_pct"] = self._vol_pct(df["vol_20"].to_numpy(dtype=float))
        return X[self.cols]

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        ref = np.sort(train["vol_20"].dropna().to_numpy(dtype=float))
        if len(ref) == 0:
            raise ValueError("no volatility history")
        self.vol_ref = ref
        X = self._X(train)
        self.clf.fit(X, train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = self._X(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
