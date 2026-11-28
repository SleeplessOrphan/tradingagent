from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "volregime_lgb_exits"
    version = "v1"
    retrain_every = 21
    strategy = {
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "profit_take_pct": 0.5,
        "stop_loss_pct": 0.5,
        "hold_days": 5,
    }

    FCOLS = ["r5", "r10", "r20", "volpct", "park10", "rsi", "inter"]

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=150, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self._feat = None
        self.fitted = False

    @staticmethod
    def _last_pct(x):
        v = x[-1]
        if np.isnan(v):
            return np.nan
        valid = x[~np.isnan(x)]
        return float(np.mean(valid <= v))

    @staticmethod
    def _feature_frame(data):
        parts = []
        for sym, g in data.groupby("symbol", sort=False):
            g = g.sort_values("date")
            c = g["close"].astype(float)
            lr = np.log(c).diff()
            f = pd.DataFrame(index=g.index)
            f["r5"] = np.log(c / c.shift(5))
            f["r10"] = np.log(c / c.shift(10))
            f["r20"] = np.log(c / c.shift(20))
            v20 = lr.rolling(20, min_periods=20).std()
            f["volpct"] = v20.rolling(252, min_periods=60).apply(Challenger._last_pct, raw=True)
            hl2 = np.log(g["high"].astype(float) / g["low"].astype(float)) ** 2
            f["park10"] = np.sqrt(hl2.rolling(10, min_periods=10).mean() / (4.0 * np.log(2.0)))
            f["rsi"] = g["rsi_14"].astype(float)
            f["inter"] = f["r5"] * f["volpct"]
            f["symbol"] = sym
            f["date"] = g["date"]
            parts.append(f)
        feat = pd.concat(parts, ignore_index=True)
        feat["_ok"] = 1.0
        return feat

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        feat = self._feature_frame(data)
        self._feat = feat
        lab = data[["symbol", "date", "y", "label_date"]]
        tr = feat.merge(lab, on=["symbol", "date"], how="left")
        train = tr.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[self.FCOLS].astype(float), train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        if self._feat is None:
            raise ValueError("model not fitted")
        key = pd.DataFrame({"symbol": rows["symbol"].values, "date": rows["date"].values})
        m = key.merge(self._feat, on=["symbol", "date"], how="left")
        ok = m["_ok"].notna().values
        p = np.full(len(m), 0.5)
        if ok.any():
            X = m.loc[ok, self.FCOLS].astype(float)
            p[ok] = self.clf.predict_proba(X)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
