"""Champion-style model: LightGBM on the baseline signals plus a causal trailing volatility percentile.
Strategy: asymmetric-exit ATM debit spreads (stronger filtering, let winners run)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, EVENT_FEATURES, Forecast

VOL_FEATURE = "vol_pct"


def _causal_pct(v: np.ndarray) -> np.ndarray:
    """Expanding percentile rank of each value within its own past (including itself)."""
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        if np.isnan(v[i]):
            continue
        past = v[: i + 1]
        past = past[~np.isnan(past)]
        out[i] = (past <= v[i]).mean()
    return out


class Challenger:
    name = "asym_debit_tight"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.62,
        "down_threshold": 0.38,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.04,
        "target_dte": 30,
        "min_dte": 22,
        "max_dte": 36,
        "hold_days": 10,
        "profit_take_pct": 1.00,
        "stop_loss_pct": 0.35,
        "max_debit_to_width": 0.75,
        "max_premium_pct": 0.05,
        "risk_per_trade_pct": 0.015,
        "size_by_confidence": True,
        "max_open_positions": 3,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.cols = list(FEATURES) + list(EVENT_FEATURES) + [VOL_FEATURE]
        self._hist = {}
        self.fitted = False

    def _build_history(self, data: pd.DataFrame) -> pd.DataFrame:
        d = data.sort_values(["date", "symbol"]).reset_index(drop=True).copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values(["symbol", "date"]).reset_index(drop=True)
        d[VOL_FEATURE] = d.groupby("symbol")["vol_20"].transform(
            lambda s: pd.Series(_causal_pct(s.to_numpy(dtype=float)), index=s.index)
        )
        self._hist = {}
        for sym, g in d.groupby("symbol", sort=False):
            self._hist[sym] = (
                g["date"].to_numpy(),
                g["vol_20"].to_numpy(dtype=float),
                g[VOL_FEATURE].to_numpy(dtype=float),
            )
        return d

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        d = self._build_history(data)
        train = d.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[self.cols], train["y"].astype(int))
        self.fitted = True
        return self

    def _vol_pct_for_rows(self, rows: pd.DataFrame) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        syms = rows["symbol"].to_numpy()
        dates = pd.to_datetime(rows["date"]).to_numpy()
        vols = rows["vol_20"].to_numpy(dtype=float)
        for i in range(len(rows)):
            h = self._hist.get(syms[i])
            if h is None:
                continue
            hd, hv, hp = h
            j = int(np.searchsorted(hd, dates[i], side="right")) - 1
            if j < 0:
                continue
            if hd[j] == dates[i]:
                out[i] = hp[j]
            elif not np.isnan(vols[i]):
                past = hv[: j + 1]
                past = past[~np.isnan(past)]
                if len(past):
                    out[i] = (past <= vols[i]).mean()
        return out

    def _matrix(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[[c for c in self.cols if c != VOL_FEATURE]].copy()
        X[VOL_FEATURE] = self._vol_pct_for_rows(rows)
        return X[self.cols]

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self._matrix(rows))[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
