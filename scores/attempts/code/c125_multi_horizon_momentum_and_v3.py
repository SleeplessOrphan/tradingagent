import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "volmom_loose"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.53,
        "down_threshold": 0.47,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.04,
        "target_dte": 30,
        "min_dte": 22,
        "max_dte": 38,
        "hold_days": 5,
        "profit_take_pct": 0.60,
        "stop_loss_pct": 0.50,
        "risk_per_trade_pct": 0.02,
        "max_open_positions": 8,
        "max_new_trades_per_day": 3,
        "size_by_confidence": True,
    }

    _C = 1.0
    _COLS = ["volpct", "mom5_volnorm", "mom20_vol60"]

    def __init__(self):
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=self._C, max_iter=2000, random_state=7),
        )
        self.table = None

    @staticmethod
    def _feats(data):
        # Every feature at row t uses only closes up to and including t (causal rolling windows).
        parts = []
        for sym, g in data.groupby("symbol", sort=False):
            g = g.sort_values("date", kind="mergesort")
            c = g["close"].astype(float)
            lr = np.log(c).diff()
            vol20 = lr.rolling(20, min_periods=20).std()
            vol60 = lr.rolling(60, min_periods=40).std()
            volpct = vol20.rolling(252, min_periods=60).rank(pct=True)
            ret5 = c / c.shift(5) - 1.0
            ret20 = c / c.shift(20) - 1.0
            z5 = ret5 / (vol20 * np.sqrt(5.0))
            z20 = ret20 / (vol60 * np.sqrt(20.0))
            parts.append(pd.DataFrame({
                "date": pd.to_datetime(g["date"]).values,
                "symbol": g["symbol"].values,
                "volpct": volpct.values,
                "mom5_volnorm": z5.values,
                "mom20_vol60": z20.values,
            }))
        f = pd.concat(parts, ignore_index=True)
        f = f.replace([np.inf, -np.inf], np.nan)
        return f.set_index(["date", "symbol"]).sort_index()

    def _X(self, rows):
        idx = pd.MultiIndex.from_arrays(
            [pd.to_datetime(rows["date"]).values, rows["symbol"].values]
        )
        f = self.table.reindex(idx).to_numpy(dtype=float)
        f[:, 0] = np.where(np.isnan(f[:, 0]), 0.5, f[:, 0])
        f[:, 1:] = np.nan_to_num(f[:, 1:], nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(f, -10.0, 10.0)

    def fit(self, data, as_of=None):
        self.table = self._feats(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = self._X(train)
        y = train["y"].astype(int).values
        self.model.fit(X, y)
        return self

    def predict_proba(self, rows):
        if self.table is None:
            raise ValueError("model not fitted")
        return self.model.predict_proba(self._X(rows))[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(x)) for s, d, x in zip(rows["symbol"], rows["date"], p)]
