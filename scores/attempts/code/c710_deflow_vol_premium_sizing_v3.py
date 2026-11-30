"""Challenger: champion (LightGBM + trailing-vol stand-aside, OTM single calls, crash-search skip, recovery q82)
with a 92/8 LightGBM + LogisticRegression blend and a graded Deflow volatility-premium conviction overlay.

Variant C (stronger, graded): the expensive-options regime is looser (VIX 252-day rank > 0.65 AND
VIX - symbol RV20 > 4 vol points). The signal is pulled toward 0.5 by up to 0.030. The pull grows with the
size of the vol premium, starting at half strength at the trigger. Cheap-vol regimes are untouched.
Base risk 2.2% per trade, at most 6 open positions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.022, 'max_open_positions': 6}
    name = "deflow_volprem_m030_graded"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    PCT_Q_RECOVER = 0.82
    RET_WINDOW = 60
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0

    W_LGB = 0.92
    W_LR = 0.08

    # Deflow overlay
    RANK_WINDOW = 252
    RANK_MIN = 60
    RANK_HI = 0.65
    PREM_HI = 4.0
    MARGIN = 0.030
    GRADED = True

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.lr = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=0.1, max_iter=500)),
        ])
        self.fitted = False
        self.vol_hist = {}
        self.vix_dates = np.array([], dtype="datetime64[ns]")
        self.vix_vals = np.array([], dtype=float)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        y = train["y"].astype(int)
        self.clf.fit(train[FEATURES], y)
        X = train[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        self.lr.fit(X, y)
        self.fitted = True
        self._build_vol(data)
        self._build_vix(data)
        return self

    def _build_vol(self, data: pd.DataFrame) -> None:
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = (
                g["ret_1"].astype(float)
                .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
                .std()
            )
            close = g["close"].astype(float).values
            rv_ann = vol.values * np.sqrt(252.0) * 100.0
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values, close, rv_ann)

    def _build_vix(self, data: pd.DataFrame) -> None:
        if "mk_vix" not in data.columns:
            self.vix_dates = np.array([], dtype="datetime64[ns]")
            self.vix_vals = np.array([], dtype=float)
            return
        s = data[["date", "mk_vix"]].copy()
        s["date"] = pd.to_datetime(s["date"])
        s["mk_vix"] = s["mk_vix"].astype(float)
        g = s.groupby("date")["mk_vix"].median().sort_index()
        self.vix_dates = g.index.values
        self.vix_vals = g.values.astype(float)

    def _recovering(self, close, idx) -> bool:
        j = idx - 1 - self.RET_WINDOW
        if j < 0:
            return False
        c1, c0 = close[idx - 1], close[j]
        if np.isnan(c1) or np.isnan(c0) or c0 <= 0:
            return False
        return bool(c1 / c0 - 1.0 > 0.0)

    def _stand_aside(self, sym, date) -> bool:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v, close, _ = hist
        idx = int(np.searchsorted(d, date, side="left"))
        if idx < self.MIN_HIST:
            return False
        cur = v[idx - 1]
        window = v[max(0, idx - self.PCT_WINDOW):idx]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < self.MIN_HIST:
            return False
        q = self.PCT_Q_RECOVER if self._recovering(close, idx) else self.PCT_Q
        thr = float(np.quantile(window, q))
        return bool(cur > thr)

    def _vix_rank(self, date, cur):
        idx = int(np.searchsorted(self.vix_dates, date, side="right"))
        window = self.vix_vals[max(0, idx - self.RANK_WINDOW):idx]
        window = window[~np.isnan(window)]
        if np.isnan(cur):
            if len(window) == 0:
                return np.nan, np.nan
            cur = float(window[-1])
        if len(window) < self.RANK_MIN:
            return np.nan, cur
        return float(np.mean(window <= cur)), cur

    def _rv20(self, sym, date, vol20_row):
        hist = self.vol_hist.get(sym)
        if hist is not None:
            d, _, _, rv = hist
            idx = int(np.searchsorted(d, date, side="right")) - 1
            if idx >= 0 and d[idx] == date and not np.isnan(rv[idx]):
                return float(rv[idx])
        if np.isnan(vol20_row):
            return np.nan
        if vol20_row < 0.2:
            return float(vol20_row * np.sqrt(252.0) * 100.0)
        if vol20_row < 5.0:
            return float(vol20_row * 100.0)
        return float(vol20_row)

    def _margin(self, rank, prem) -> float:
        if np.isnan(rank) or np.isnan(prem):
            return 0.0
        if rank <= self.RANK_HI or prem <= self.PREM_HI:
            return 0.0
        if not self.GRADED:
            return self.MARGIN
        scale = min(1.0, (prem - self.PREM_HI) / 5.0 + 0.5)
        return self.MARGIN * scale

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p_lgb = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        X = rows[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
        p_lr = self.lr.predict_proba(X)[:, 1].astype(float)
        p = (self.W_LGB * p_lgb + self.W_LR * p_lr).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(len(p), np.nan)
        vol20 = rows["vol_20"].astype(float).values if "vol_20" in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
                continue
            if p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
                continue
            rank, cur_vix = self._vix_rank(dates[i], vix[i])
            rv = self._rv20(syms[i], dates[i], vol20[i])
            prem = cur_vix - rv if not (np.isnan(cur_vix) or np.isnan(rv)) else np.nan
            m = self._margin(rank, prem)
            if m > 0.0:
                dev = p[i] - 0.5
                p[i] = 0.5 + np.sign(dev) * max(abs(dev) - m, 0.0)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
