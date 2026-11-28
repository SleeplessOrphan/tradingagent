import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "invvol_gentle"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.58,
        "down_threshold": 0.42,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.05,
        "target_dte": 21,
        "min_dte": 10,
        "max_dte": 40,
        "hold_days": 5,
        "profit_take_pct": None,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.025,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    # inverse-vol scaling parameters: ratio = (median_vol / vol_20) ** power, clipped to [lo, hi].
    # The ratio shrinks the forecast toward 0.5 when realised vol is above its training median,
    # which lowers confidence-based sizing and trade frequency in turbulent regimes.
    vol_power = 0.5
    vol_lo = 0.7
    vol_hi = 1.3

    def __init__(self):
        # deterministic: fixed seed, single thread
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.vol_median = 0.01
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        v = pd.to_numeric(train["vol_20"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        v = v[v > 0]
        self.vol_median = float(v.median()) if len(v) else 0.01
        if not np.isfinite(self.vol_median) or self.vol_median <= 0:
            self.vol_median = 0.01
        self.fitted = True
        return self

    def _shrink(self, rows: pd.DataFrame, p: np.ndarray) -> np.ndarray:
        vol = pd.to_numeric(rows["vol_20"], errors="coerce").to_numpy(dtype=float)
        vol = np.where(np.isfinite(vol) & (vol > 0), vol, self.vol_median)
        ratio = (self.vol_median / vol) ** self.vol_power
        ratio = np.clip(ratio, self.vol_lo, self.vol_hi)
        return np.clip(0.5 + (p - 0.5) * ratio, 0.0, 1.0)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1]
        return self._shrink(rows, np.asarray(p, dtype=float))

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
