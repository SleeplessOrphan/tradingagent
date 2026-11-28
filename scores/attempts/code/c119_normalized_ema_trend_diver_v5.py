import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from agent.model import Forecast


class Challenger:
    name = "ema_div_logreg_c05_strict"
    version = "v4"
    retrain_every = 21
    strategy = {
        "horizon_days": 8,
        "structure": "debit",
        "direction": "both",
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 40,
        "hold_days": 8,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "spread_width_pct": 0.03,
        "profit_take_pct": 0.65,
        "stop_loss_pct": 0.5,
        "risk_per_trade_pct": 0.02,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
    }

    C = 0.05
    _COLS = ["vp10", "vp20", "vp60", "ema_div"]

    def __init__(self):
        self.model = None
        self._feat = None

    def _build_feats(self, data):
        # Every feature at date t uses only closes/highs/lows up to and including t,
        # except ema_div which is shifted by one bar. Computed per symbol in date order.
        d = data[["date", "symbol", "high", "low", "close"]].sort_values(["symbol", "date"])
        parts = []
        for sym, s in d.groupby("symbol", sort=False):
            c = s["close"].astype(float)
            h = s["high"].astype(float)
            l = s["low"].astype(float)
            ret = c.pct_change()
            f = pd.DataFrame(index=s.index)
            for w in (10, 20, 60):
                vol = ret.rolling(w, min_periods=w).std()
                f[f"vp{w}"] = vol.rolling(252, min_periods=60).rank(pct=True)
            prev = c.shift(1)
            tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
            atr = tr.rolling(20, min_periods=20).mean()
            ema5 = c.ewm(span=5, adjust=False).mean()
            ema20 = c.ewm(span=20, adjust=False).mean()
            f["ema_div"] = ((ema5 - ema20) / atr.replace(0.0, np.nan)).shift(1)
            f["date"] = s["date"].values
            f["symbol"] = sym
            parts.append(f)
        out = pd.concat(parts)
        out = out.set_index(["date", "symbol"])
        return out[self._COLS]

    def fit(self, data, as_of=None):
        self._feat = self._build_feats(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        key = pd.MultiIndex.from_arrays([train["date"].values, train["symbol"].values])
        X = self._feat.reindex(key).to_numpy(dtype=float)
        y = train["y"].astype(int).to_numpy()
        ok = np.isfinite(X).all(axis=1)
        X, y = X[ok], y[ok]
        if len(y) < 500 or len(np.unique(y)) < 2:
            raise ValueError("not enough training data")
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=1000))
        self.model.fit(X, y)
        return self

    def predict_proba(self, rows):
        key = pd.MultiIndex.from_arrays([rows["date"].values, rows["symbol"].values])
        X = self._feat.reindex(key).to_numpy(dtype=float)
        out = np.full(len(rows), 0.5)
        ok = np.isfinite(X).all(axis=1)
        if ok.any():
            out[ok] = self.model.predict_proba(X[ok])[:, 1]
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
