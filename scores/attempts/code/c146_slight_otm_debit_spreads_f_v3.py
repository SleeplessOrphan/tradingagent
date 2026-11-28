"""Challenger C: LightGBM on FEATURES plus trailing vol percentile, weaker filtering with more trades on OTM debit spreads."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

VOL_WIN = 252
VOL_MIN = 60
SEED = 7


def _build_history(data):
    dates = pd.to_datetime(data["date"]).values.astype("datetime64[ns]")
    syms = data["symbol"].astype(str).values
    vols = data["vol_20"].astype(float).values
    pct = np.full(len(vols), np.nan)
    hist = {}
    for s in np.unique(syms):
        pos = np.where(syms == s)[0]
        pos = pos[np.argsort(dates[pos], kind="stable")]
        dv = dates[pos]
        vv = vols[pos]
        hist[s] = (dv, vv)
        for k in range(len(pos)):
            x = vv[k]
            if np.isnan(x):
                continue
            prior = vv[max(0, k - VOL_WIN + 1):k]
            w = np.append(prior[~np.isnan(prior)], x)
            if len(w) >= VOL_MIN:
                pct[pos[k]] = float(np.mean(w <= x))
    return hist, pct


class Challenger:
    name = "c041_otm_debit_c"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 8,
        "up_threshold": 0.54,
        "down_threshold": 0.46,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.005,
        "spread_width_pct": 0.025,
        "target_dte": 35,
        "min_dte": 26,
        "max_dte": 45,
        "hold_days": 10,
        "profit_take_pct": 0.9,
        "stop_loss_pct": 0.6,
        "max_debit_to_width": 0.45,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.012,
        "size_by_confidence": False,
        "max_open_positions": 6,
        "max_new_trades_per_day": 3,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=SEED, n_jobs=1, deterministic=True, verbose=-1,
        )
        self._hist = {}
        self.fitted = False

    def _vol_pct_rows(self, rows):
        out = np.full(len(rows), np.nan)
        syms = rows["symbol"].astype(str).values
        dates = pd.to_datetime(rows["date"]).values.astype("datetime64[ns]")
        vols = rows["vol_20"].astype(float).values
        for j in range(len(rows)):
            x = vols[j]
            if np.isnan(x):
                continue
            h = self._hist.get(syms[j])
            if h is not None:
                hd, hv = h
                i = int(np.searchsorted(hd, dates[j], side="left"))
                prior = hv[max(0, i - VOL_WIN + 1):i]
            else:
                prior = np.array([], dtype=float)
            w = np.append(prior[~np.isnan(prior)], x)
            if len(w) >= VOL_MIN:
                out[j] = float(np.mean(w <= x))
        return out

    def _matrix(self, rows):
        X = rows[FEATURES].astype(float).copy()
        X["vol_pct"] = self._vol_pct_rows(rows)
        return X

    def fit(self, data, as_of=None) -> "Challenger":
        self._hist, pct = _build_history(data)
        mask = data["y"].notna()
        if as_of is not None:
            mask = mask & (data["label_date"] <= as_of)
        mask = mask.values
        tr = data[mask]
        if tr["y"].nunique() < 2 or len(tr) < 500:
            raise ValueError("not enough training data")
        X = tr[FEATURES].astype(float).copy()
        X["vol_pct"] = pct[mask]
        self.clf.fit(X, tr["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows) -> np.ndarray:
        if len(rows) == 0:
            return np.array([], dtype=float)
        return self.clf.predict_proba(self._matrix(rows))[:, 1]

    def forecast(self, rows) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
