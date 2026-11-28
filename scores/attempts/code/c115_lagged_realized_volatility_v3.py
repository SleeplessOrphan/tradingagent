from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


def _rv_ratio_table(data: pd.DataFrame) -> pd.Series:
    # causal: rv5 and rv21 at a row use closes up to the previous bar only (shift(1))
    d = data[["date", "symbol", "close"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["symbol", "date"])
    d["_r"] = d.groupby("symbol")["close"].pct_change()
    s5 = d.groupby("symbol")["_r"].transform(lambda x: x.rolling(5, min_periods=5).std().shift(1))
    s21 = d.groupby("symbol")["_r"].transform(lambda x: x.rolling(21, min_periods=21).std().shift(1))
    ratio = (s5 / (s21 + 1e-6)).clip(0.2, 5.0)
    vals = np.log(ratio.to_numpy(dtype=float))
    idx = pd.MultiIndex.from_arrays([d["date"].to_numpy(), d["symbol"].to_numpy()])
    out = pd.Series(vals, index=idx)
    out = out[~out.index.duplicated(keep="last")]
    return out


class Challenger:
    name = "rv_ratio_damped_strong"
    version = "v1"
    retrain_every = 21
    strategy = {
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "profit_take_pct": 0.5,
    }

    _C = 0.5
    # momentum slopes modulated by the vol regime, plus a damping step in expansion regimes
    _interactions = ("ret_5", "ret_20", "gap_sma10")
    _damp_expansion = True

    def __init__(self):
        self.clf = None
        self.scaler = None
        self._rv = None

    # ---- feature construction -------------------------------------------------
    def _lookup_log_rv(self, rows: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays(
            [pd.to_datetime(rows["date"]).to_numpy(), rows["symbol"].to_numpy()]
        )
        v = self._rv.reindex(idx).to_numpy(dtype=float)
        return v

    def _matrix(self, rows: pd.DataFrame) -> np.ndarray:
        base = rows[FEATURES].to_numpy(dtype=float)
        lr = self._lookup_log_rv(rows)
        cols = [base, lr.reshape(-1, 1)]
        for c in self._interactions:
            cols.append((lr * rows[c].to_numpy(dtype=float)).reshape(-1, 1))
        return np.column_stack(cols)

    # ---- fit / predict --------------------------------------------------------
    def fit(self, data, as_of=None) -> "Challenger":
        self._rv = _rv_ratio_table(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        X = self._matrix(train)
        y = train["y"].to_numpy(dtype=int)
        ok = np.isfinite(X).all(axis=1)
        X, y = X[ok], y[ok]
        if len(np.unique(y)) < 2 or len(y) < 500:
            raise ValueError("not enough training data")
        self.scaler = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=self._C, max_iter=2000, random_state=7)
        self.clf.fit(self.scaler.transform(X), y)
        return self

    def predict_proba(self, rows) -> np.ndarray:
        X = self._matrix(rows)
        X = np.where(np.isfinite(X), X, self.scaler.mean_)
        p = self.clf.predict_proba(self.scaler.transform(X))[:, 1]
        if self._damp_expansion:
            lr = self._lookup_log_rv(rows)
            lr = np.where(np.isfinite(lr), lr, 0.0)
            # expansion regime (rv5 > rv21): halve the conviction toward 0.5
            shrink = np.where(lr > 0.0, 0.5, 1.0)
            p = 0.5 + (p - 0.5) * shrink
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
