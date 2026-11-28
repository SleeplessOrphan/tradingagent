import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import Forecast


class Challenger:
    name = "gk_vol_logit_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "structure": "debit",
        "up_threshold": 0.57,
        "down_threshold": 0.43,
        "target_dte": 30,
        "min_dte": 24,
        "max_dte": 38,
        "hold_days": 8,
        "profit_take_pct": 0.60,
        "stop_loss_pct": 0.50,
        "spread_width_pct": 0.035,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": True,
        "max_open_positions": 4,
        "max_new_trades_per_day": 2,
    }

    FEATS = ["vp10", "vp20", "vp60", "gk5", "gk20", "gk_ratio", "mom5"]
    C = 0.2

    def __init__(self):
        self.clf = LogisticRegression(C=self.C, penalty="l2", max_iter=1000)
        self.mu = None
        self.sd = None
        self._fi = None
        self.fitted = False

    @staticmethod
    def _build(bars):
        # causal features per (symbol, date): each value uses only that symbol's bars up to its date
        b = bars[["date", "symbol", "open", "high", "low", "close"]].copy()
        b["date"] = pd.to_datetime(b["date"])
        b = b.sort_values(["symbol", "date"]).reset_index(drop=True)
        o = b["open"].astype(float).clip(lower=1e-9)
        h = b["high"].astype(float).clip(lower=1e-9)
        lo = b["low"].astype(float).clip(lower=1e-9)
        c = b["close"].astype(float).clip(lower=1e-9)
        sym = b["symbol"]
        # Garman-Klass daily variance
        gkd = 0.5 * np.log(h / lo) ** 2 - (2 * math.log(2) - 1) * np.log(c / o) ** 2
        b["gkd"] = np.maximum(gkd.to_numpy(), 0.0)
        b["ret"] = np.log(c / c.groupby(sym).shift(1))
        b["mom5"] = c / c.groupby(sym).shift(5) - 1.0
        b["gkm5"] = b.groupby("symbol")["gkd"].transform(lambda x: x.rolling(5, min_periods=5).mean())
        b["gkm20"] = b.groupby("symbol")["gkd"].transform(lambda x: x.rolling(20, min_periods=20).mean())
        b["gk5"] = np.sqrt(b["gkm5"].clip(lower=0))
        b["gk20"] = np.sqrt(b["gkm20"].clip(lower=0))
        b["gk_ratio"] = b["gk5"] / (b["gk20"] + 1e-9)
        b["v10"] = b.groupby("symbol")["ret"].transform(lambda x: x.rolling(10, min_periods=10).std())
        b["v20"] = b.groupby("symbol")["ret"].transform(lambda x: x.rolling(20, min_periods=20).std())
        b["v60"] = b.groupby("symbol")["ret"].transform(lambda x: x.rolling(60, min_periods=60).std())
        # trailing percentile of each volatility within its own last ~252 days
        b["vp10"] = b.groupby("symbol")["v10"].transform(lambda x: x.rolling(252, min_periods=60).rank(pct=True))
        b["vp20"] = b.groupby("symbol")["v20"].transform(lambda x: x.rolling(252, min_periods=60).rank(pct=True))
        b["vp60"] = b.groupby("symbol")["v60"].transform(lambda x: x.rolling(252, min_periods=60).rank(pct=True))
        return b[["date", "symbol"] + Challenger.FEATS]

    def fit(self, data, as_of=None):
        feat = self._build(data)
        tr = data.dropna(subset=["y"])
        if as_of is not None:
            tr = tr[tr["label_date"] <= as_of]
        tr = tr[["date", "symbol", "y"]].copy()
        tr["date"] = pd.to_datetime(tr["date"])
        tr = tr.merge(feat, on=["date", "symbol"], how="inner").dropna(subset=self.FEATS)
        if tr["y"].nunique() < 2 or len(tr) < 500:
            raise ValueError("not enough training data")
        X = tr[self.FEATS].to_numpy(float)
        y = tr["y"].astype(int).to_numpy()
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-9
        self.clf.fit((X - self.mu) / self.sd, y)
        self._fi = feat.set_index(["symbol", "date"])[self.FEATS]
        self.fitted = True
        return self

    def predict_proba(self, rows):
        if self._fi is None:
            raise ValueError("model not fitted")
        syms = rows["symbol"].to_numpy()
        dates = pd.to_datetime(rows["date"]).to_numpy()
        idx = pd.MultiIndex.from_arrays([syms, dates], names=["symbol", "date"])
        X = self._fi.reindex(idx).to_numpy(float)
        Xs = np.nan_to_num((X - self.mu) / self.sd, nan=0.0, posinf=0.0, neginf=0.0)
        p = self.clf.predict_proba(Xs)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
