"""Challenger: champion v12 + Deflow volatility-premium entry filter (variant A: spec settings).

vix_rank = 252-day rolling rank of VIX (min/max), vol_prem = VIX - symbol 20-day annualised realised vol (pct pts).
Stand aside when vix_rank > 0.55 AND vol_prem > 2.0. Both quantities are also added as LightGBM inputs."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.021, 'max_open_positions': 6}
    name = "v12_deflow_volprem_a"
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

    USE_FEATS = True
    RANK_WIN = 252
    RANK_MIN = 60
    RANK_THR = 0.55
    PREM_THR = 2.0
    EXTRA = ["vix_rank", "vol_prem"]

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.vix_dates = np.array([], dtype="datetime64[ns]")
        self.vix_vals = np.array([], dtype=float)

    # ---------- deflow quantities ----------
    def _vectorized(self, data: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=data.index)
        dates = pd.to_datetime(data["date"])
        if "mk_vix" in data.columns:
            vix_by_date = data.assign(_d=dates).groupby("_d")["mk_vix"].first().astype(float).sort_index()
        else:
            vix_by_date = pd.Series(np.nan, index=pd.DatetimeIndex(sorted(dates.unique())))
        mn = vix_by_date.rolling(self.RANK_WIN, min_periods=self.RANK_MIN).min()
        mx = vix_by_date.rolling(self.RANK_WIN, min_periods=self.RANK_MIN).max()
        rank = (vix_by_date - mn) / (mx - mn + 1e-8)
        tmp = data[["symbol"]].copy()
        tmp["_d"] = dates
        tmp["r"] = data["ret_1"].astype(float)
        tmp = tmp.sort_values(["symbol", "_d"])
        rv = tmp.groupby("symbol")["r"].transform(
            lambda s: s.rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std()
        ) * math.sqrt(252) * 100.0
        rv = rv.reindex(data.index)
        out["vix_rank"] = dates.map(rank).astype(float).values
        out["vol_prem"] = dates.map(vix_by_date).astype(float).values - rv.values
        return out

    def _row_deflow(self, sym, date, vix_cur, ret_cur):
        # VIX rank: prior dates (strictly before) plus the row's own VIX
        rank = np.nan
        idx = int(np.searchsorted(self.vix_dates, date, side="left"))
        prev = self.vix_vals[max(0, idx - (self.RANK_WIN - 1)):idx]
        if not np.isnan(vix_cur):
            w = np.concatenate([prev, [vix_cur]])
            w = w[~np.isnan(w)]
            if len(w) >= self.RANK_MIN:
                rank = (vix_cur - w.min()) / (w.max() - w.min() + 1e-8)
        # realised vol: prior 19 returns plus the row's own return
        rv = np.nan
        hist = self.vol_hist.get(sym)
        if hist is not None and not np.isnan(ret_cur):
            d, _, _, r = hist
            j = int(np.searchsorted(d, date, side="left"))
            pr = r[max(0, j - (self.VOL_WINDOW - 1)):j]
            w = np.concatenate([pr, [ret_cur]])
            if len(w) == self.VOL_WINDOW and not np.isnan(w).any():
                rv = float(np.std(w, ddof=1)) * math.sqrt(252) * 100.0
        prem = vix_cur - rv if not (np.isnan(vix_cur) or np.isnan(rv)) else np.nan
        return float(rank), float(prem)

    def _deflow_rows(self, rows: pd.DataFrame):
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(len(rows), np.nan)
        ret = rows["ret_1"].astype(float).values
        rk = np.full(len(rows), np.nan)
        pm = np.full(len(rows), np.nan)
        for i in range(len(rows)):
            rk[i], pm[i] = self._row_deflow(syms[i], dates[i], vix[i], ret[i])
        return rk, pm

    # ---------- fit ----------
    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        self._build_hist(data)
        mask = data["y"].notna()
        if as_of is not None:
            mask &= data["label_date"] <= as_of
        train = data[mask]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = train[FEATURES].copy()
        if self.USE_FEATS:
            ex = self._vectorized(data).loc[train.index]
            for c in self.EXTRA:
                X[c] = ex[c].values
        self.clf.fit(X, train["y"].astype(int))
        self.fitted = True
        return self

    def _build_hist(self, data: pd.DataFrame) -> None:
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            r = g["ret_1"].astype(float)
            vol = r.rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std()
            close = g["close"].astype(float).values
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values, close, r.values)
        dates = pd.to_datetime(data["date"])
        if "mk_vix" in data.columns:
            vb = data.assign(_d=dates).groupby("_d")["mk_vix"].first().astype(float).sort_index()
        else:
            vb = pd.Series(np.nan, index=pd.DatetimeIndex(sorted(dates.unique())))
        self.vix_dates = vb.index.values
        self.vix_vals = vb.values.astype(float)

    # ---------- champion filters ----------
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

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        rk, pm = self._deflow_rows(rows)
        X = rows[FEATURES].copy()
        if self.USE_FEATS:
            X["vix_rank"] = rk
            X["vol_prem"] = pm
        p = self.clf.predict_proba(X)[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
            elif (not np.isnan(rk[i]) and not np.isnan(pm[i])
                  and rk[i] > self.RANK_THR and pm[i] > self.PREM_THR):
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
