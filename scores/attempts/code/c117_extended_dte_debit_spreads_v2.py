import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


class Challenger:
    name = "vol_pct_spread_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 8,
        "up_threshold": 0.62,
        "down_threshold": 0.38,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 38,
        "min_dte": 30,
        "max_dte": 45,
        "hold_days": 8,
        "profit_take_pct": 0.70,
        "stop_loss_pct": 0.50,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": True,
        "max_open_positions": 3,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    VOL_WIN = 252
    VOL_MIN = 60
    SEED = 7

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._cols = list(FEATURES) + ["vol_pct"]
        self._pct_map = {}
        self._hist = {}

    def _rolling_pct(self, df):
        # df sorted by symbol then date; each value uses only that symbol's trailing history (causal)
        s = df.groupby("symbol", sort=False)["vol_20"].transform(
            lambda x: x.rolling(self.VOL_WIN, min_periods=self.VOL_MIN).rank(pct=True)
        )
        return s.fillna(0.5).to_numpy(dtype=float)

    def fit(self, data, as_of=None):
        df = data.sort_values(["symbol", "date"], kind="mergesort").copy()
        df["vol_pct"] = self._rolling_pct(df)
        self._pct_map = {
            (d, s): float(p) for d, s, p in zip(df["date"], df["symbol"], df["vol_pct"])
        }
        self._hist = {}
        for sym, g in df.groupby("symbol", sort=False):
            self._hist[sym] = (
                pd.DatetimeIndex(pd.to_datetime(g["date"])),
                g["vol_20"].to_numpy(dtype=float),
            )
        train = df.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) < 500 or train["y"].nunique() < 2:
            self.fitted = False
            return self
        self.clf.fit(train[self._cols], train["y"].astype(int))
        self.fitted = True
        return self

    def _fallback(self, sym, d, v):
        h = self._hist.get(sym)
        if h is None or v is None or not np.isfinite(v):
            return 0.5
        dates, vols = h
        k = dates.searchsorted(pd.Timestamp(d), side="right")
        past = vols[max(0, k - (self.VOL_WIN - 1)):k]
        past = past[np.isfinite(past)]
        if len(past) + 1 < self.VOL_MIN:
            return 0.5
        arr = np.append(past, float(v))
        return float((arr <= v).mean())

    def _pct_for(self, rows):
        out = np.full(len(rows), 0.5)
        for i, (d, s, v) in enumerate(zip(rows["date"], rows["symbol"], rows["vol_20"])):
            key = (d, s)
            if key in self._pct_map:
                out[i] = self._pct_map[key]
            else:
                out[i] = self._fallback(s, d, v)
        return out

    def predict_proba(self, rows):
        n = len(rows)
        if n == 0 or not self.fitted:
            return np.full(n, 0.5)
        X = rows[list(FEATURES)].copy()
        X["vol_pct"] = self._pct_for(rows)
        return self.clf.predict_proba(X[self._cols])[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
