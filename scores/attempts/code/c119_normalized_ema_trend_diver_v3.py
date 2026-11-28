import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import Forecast

_COLS = ["vp10", "vp20", "vp60", "trend"]


def _feature_frame(data):
    # All features are causal: rolling/ewm/shift use only current and past bars of the same symbol.
    d = data[["date", "symbol", "high", "low", "close", "vol_20"]].copy()
    d = d.sort_values(["symbol", "date"], kind="mergesort")
    prev_close = d.groupby("symbol", sort=False)["close"].shift(1)
    tr = pd.concat(
        [d["high"] - d["low"], (d["high"] - prev_close).abs(), (d["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    d["tr"] = tr
    d["atr20"] = d.groupby("symbol", sort=False)["tr"].transform(
        lambda s: s.rolling(20, min_periods=20).mean())
    d["ema5"] = d.groupby("symbol", sort=False)["close"].transform(
        lambda s: s.ewm(span=5, adjust=False).mean())
    d["ema20"] = d.groupby("symbol", sort=False)["close"].transform(
        lambda s: s.ewm(span=20, adjust=False).mean())
    atr = d["atr20"].where(d["atr20"] > 0)
    d["div"] = (d["ema5"] - d["ema20"]) / atr
    d["trend"] = d.groupby("symbol", sort=False)["div"].shift(1)
    for w, name in [(10, "vp10"), (20, "vp20"), (60, "vp60")]:
        d[name] = d.groupby("symbol", sort=False)["vol_20"].transform(
            lambda s, w=w: s.rolling(w, min_periods=w).rank(pct=True))
    return d[_COLS]


class Challenger:
    name = "trend_logreg_strong"
    version = "v3"
    retrain_every = 21
    strategy = {
        "horizon_days": 10,
        "up_threshold": 0.62,
        "down_threshold": 0.38,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 40,
        "hold_days": 8,
        "profit_take_pct": 0.65,
        "stop_loss_pct": 0.50,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    _C = 0.05

    def __init__(self):
        self._scaler = None
        self._clf = None
        self._tbl = None

    def fit(self, data, as_of=None):
        data = data.reset_index(drop=True)
        F = _feature_frame(data)
        tbl = F.copy()
        tbl["symbol"] = data["symbol"].values
        tbl["date"] = data["date"].values
        self._tbl = tbl.set_index(["symbol", "date"]).sort_index()

        mask = data["y"].notna() & F[_COLS].notna().all(axis=1)
        if as_of is not None:
            mask = mask & (data["label_date"] <= as_of)
        X = F.loc[mask, _COLS].values
        y = data.loc[mask, "y"].astype(int).values
        if len(y) < 500 or len(np.unique(y)) < 2:
            self._clf = None
            self._scaler = None
            return self
        self._scaler = StandardScaler().fit(X)
        self._clf = LogisticRegression(C=self._C, penalty="l2", max_iter=1000, random_state=7)
        self._clf.fit(self._scaler.transform(X), y)
        return self

    def predict_proba(self, rows):
        n = len(rows)
        if n == 0:
            return np.zeros(0)
        if self._clf is None or self._tbl is None:
            return np.full(n, 0.5)
        keys = pd.MultiIndex.from_tuples(list(zip(rows["symbol"].values, rows["date"].values)))
        sub = self._tbl.reindex(keys)[_COLS].values.astype(float)
        bad = ~np.isfinite(sub).all(axis=1)
        filled = np.where(np.isfinite(sub), sub, self._scaler.mean_)
        Xs = self._scaler.transform(filled)
        p = self._clf.predict_proba(Xs)[:, 1].astype(float)
        p[bad] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
