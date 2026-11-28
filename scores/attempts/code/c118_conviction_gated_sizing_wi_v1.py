import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "c040_vol_gate_a"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.58,
        "down_threshold": 0.42,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.035,
        "target_dte": 30,
        "min_dte": 24,
        "max_dte": 38,
        "hold_days": 7,
        "profit_take_pct": 0.60,
        "stop_loss_pct": 0.45,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=150,
            min_samples_leaf=200,
            l2_regularization=5.0,
            random_state=7,
        )
        self.cols = list(FEATURES) + ["vol_pct"]
        self.vp = {}
        self.ok = False

    @staticmethod
    def _vol_pct(d):
        # trailing percentile of the symbol's own 20-day vol over the past ~year (causal)
        out = d.groupby("symbol")["vol_20"].transform(
            lambda s: s.rolling(252, min_periods=60).rank(pct=True)
        )
        return out.fillna(0.5).values

    def fit(self, data, as_of=None):
        d = data.sort_values(["symbol", "date"]).copy()
        d["vol_pct"] = self._vol_pct(d)
        self.vp = {
            (s, pd.Timestamp(t)): float(v)
            for s, t, v in zip(d["symbol"], d["date"], d["vol_pct"])
        }
        train = d.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) >= 50 and train["y"].nunique() >= 2:
            self.clf.fit(train[self.cols].values, train["y"].astype(int).values)
            self.ok = True
        else:
            self.ok = False
        return self

    def _matrix(self, rows):
        X = rows[list(FEATURES)].values.astype(float)
        vp = np.array(
            [self.vp.get((s, pd.Timestamp(t)), 0.5) for s, t in zip(rows["symbol"], rows["date"])],
            dtype=float,
        ).reshape(-1, 1)
        return np.hstack([X, vp])

    def predict_proba(self, rows):
        if len(rows) == 0:
            return np.array([])
        if not self.ok:
            return np.full(len(rows), 0.5)
        p = self.clf.predict_proba(self._matrix(rows))[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
