"""Champion LogReg with a lagged trend-alignment filter (weak: only clearly counter-trend signals are blocked)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


class Challenger:
    name = "logreg_trend_weak"
    version = "v1"
    retrain_every = 21

    LONG_T = 0.58
    SHORT_T = 0.42
    BAND = 0.01        # lagged gap must be beyond -1% / +1% to count as counter-trend
    STRONG = False     # if True, also block when the current-day gap is counter-trend

    def __init__(self):
        self.clf = LogisticRegression(C=1.0, max_iter=1000)
        self.mu = None
        self.sd = None
        self.fitted = False
        self._hist = None

    def _scale(self, X):
        return (X - self.mu) / self.sd

    def fit(self, data, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = train[FEATURES].to_numpy(dtype=float)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        self.clf.fit(np.nan_to_num(self._scale(X)), train["y"].astype(int).to_numpy())
        # history of the SMA50 gap, used only for lookups strictly before each row's date
        h = data[["date", "symbol", "gap_sma50"]].copy()
        h["date"] = pd.to_datetime(h["date"])
        self._hist = h.dropna().sort_values("date").reset_index(drop=True)
        self.fitted = True
        return self

    def _lagged_gap(self, rows) -> np.ndarray:
        r = pd.DataFrame({
            "date": pd.to_datetime(rows["date"]).values,
            "symbol": rows["symbol"].astype(str).values,
            "_i": np.arange(len(rows)),
        }).sort_values("date")
        h = self._hist.copy()
        h["symbol"] = h["symbol"].astype(str)
        h = h.rename(columns={"gap_sma50": "lag_gap"})
        m = pd.merge_asof(
            r, h, on="date", by="symbol", allow_exact_matches=False
        )
        m = m.sort_values("_i")
        return m["lag_gap"].to_numpy(dtype=float)

    def predict_proba(self, rows) -> np.ndarray:
        X = rows[FEATURES].to_numpy(dtype=float)
        p = self.clf.predict_proba(np.nan_to_num(self._scale(X)))[:, 1].astype(float)
        lag = self._lagged_gap(rows)
        cur = rows["gap_sma50"].to_numpy(dtype=float)
        b = self.BAND
        counter_up = (p >= self.LONG_T) & (lag < -b)
        counter_dn = (p <= self.SHORT_T) & (lag > b)
        if self.STRONG:
            counter_up = counter_up | ((p >= self.LONG_T) & (cur < -b))
            counter_dn = counter_dn | ((p <= self.SHORT_T) & (cur > b))
        mask = counter_up | counter_dn
        p = p.copy()
        p[mask] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
