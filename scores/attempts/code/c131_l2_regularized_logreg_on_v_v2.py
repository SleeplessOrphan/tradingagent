"""Challenger: L2-regularised logistic regression on trailing volatility percentiles (C=0.05, balanced)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, PRICE_COLUMNS, Forecast


def _clean_sorted(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.sort(x[np.isfinite(x)])


def _to_pct(values, ref: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, 0.5)
    if len(ref) == 0:
        return out
    ok = np.isfinite(values)
    out[ok] = np.searchsorted(ref, values[ok], side="right") / len(ref)
    return out


class Challenger:
    name = "vol_pct_logreg_c005"
    version = "v1"
    retrain_every = 21
    strategy = {
        "structure": "debit",
        "target_dte": 35,
        "min_dte": 28,
        "max_dte": 42,
        "spread_width_pct": 0.04,
        "horizon_days": 5,
        "hold_days": 5,
        "profit_take_pct": 0.50,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 3,
        "up_threshold": 0.56,
        "down_threshold": 0.44,
    }

    C = 0.05

    def __init__(self):
        self.clf = LogisticRegression(
            C=self.C, penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=1000
        )
        self.ref = {}
        self.rv_map = None
        self.fitted = False

    @staticmethod
    def _rv60(data: pd.DataFrame) -> pd.Series:
        # causal 60-day realised vol of daily returns, per symbol (uses only past and current bars)
        r = data.groupby("symbol")["ret_1"].transform(
            lambda s: s.rolling(60, min_periods=40).std()
        )
        idx = pd.MultiIndex.from_arrays([data["date"].values, data["symbol"].values])
        return pd.Series(r.values.astype(float), index=idx)

    def _lookup(self, rows: pd.DataFrame) -> np.ndarray:
        if self.rv_map is None:
            return np.full(len(rows), np.nan)
        idx = pd.MultiIndex.from_arrays([rows["date"].values, rows["symbol"].values])
        return self.rv_map.reindex(idx).values.astype(float)

    def _features(self, rows: pd.DataFrame) -> np.ndarray:
        cols = [
            _to_pct(rows["vol_20"].values, self.ref.get("vol20", np.array([]))),
            _to_pct(self._lookup(rows), self.ref.get("rv60", np.array([]))),
            _to_pct(rows["vol_ratio"].values, self.ref.get("volratio", np.array([]))),
        ]
        return np.column_stack(cols)

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        full = data.reset_index(drop=True)
        rv = self._rv60(full)
        self.rv_map = rv[~rv.index.duplicated(keep="last")]

        mask = full["y"].notna()
        if as_of is not None:
            mask = mask & (full["label_date"] <= as_of)
        train = full[mask]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")

        rv_train = rv.values[mask.values]
        self.ref = {
            "vol20": _clean_sorted(train["vol_20"].values),
            "rv60": _clean_sorted(rv_train),
            "volratio": _clean_sorted(train["vol_ratio"].values),
        }
        X = self._features(train)
        self.clf.fit(X, train["y"].astype(int).values)
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = self._features(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
