"""Challenger: v14 champion (92/8 LightGBM/LR blend, 70/30 full/recent LightGBM, trailing-vol stand-aside,
crash-search skip, OTM single options, SPY gated by Deflow) plus a narrow calm-uptrend Trend lift on mega-tech.

Variant A (weak lift). The literal band in the spec (0.488..0.503) cannot change any trade: the up_threshold
is the default 0.58, and a 15% blend with a Trend probability of at most about 0.8 adds no more than about
0.045. So the "marginal zone" is taken relative to the real entry threshold, as the band just below it:
0.55 <= p_base < 0.58. The lift only applies on AAPL/MSFT/NVDA, when close > 50d SMA and p_trend > 0.55, and
uses p = 0.85 p_base + 0.15 p_trend. All other probabilities are identical to the champion. The Trend
forecaster is a deterministic vol-normalised trend score (20d return, gap to SMA50 and SMA10-vs-50, each
divided by realised vol) passed through a logistic squash."""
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
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "v14_tech_trend_lift_weak"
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

    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

    SPY = "SPY"
    VRP_MARGIN = 2.0
    IVR_MIN = 0.40
    IVR_WINDOW = 252
    IVR_MIN_HIST = 60

    # Trend lift
    TECH = ("AAPL", "MSFT", "NVDA")
    BAND_LO = 0.55
    BAND_HI = 0.58
    TREND_W = 0.15
    TREND_MIN = 0.55
    TREND_K = 0.6
    VIX_MAX = None

    def __init__(self):
        self.clf = self._make_lgb()
        self.clf_recent = self._make_lgb()
        self.has_recent = False
        self.lr = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=self.LR_C, max_iter=500)),
        ])
        self.fitted = False
        self.vol_hist = {}
        self.vix_dates = np.array([], dtype="datetime64[ns]")
        self.vix_vals = np.array([], dtype=float)
        self.vol_scale = 1.0

    @staticmethod
    def _make_lgb():
        return LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )

    @staticmethod
    def _X(df):
        return df[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        y = train["y"].astype(int)
        X = self._X(train)
        self.clf.fit(train[FEATURES], y)
        self.lr.fit(X, y)

        dates = np.sort(pd.to_datetime(train["date"]).unique())
        self.has_recent = False
        if len(dates) > self.RECENT_DAYS:
            cutoff = dates[-self.RECENT_DAYS]
            rec = train[pd.to_datetime(train["date"]) >= cutoff]
            if len(rec) >= 500 and rec["y"].nunique() == 2:
                self.clf_recent = self._make_lgb()
                self.clf_recent.fit(rec[FEATURES], rec["y"].astype(int))
                self.has_recent = True

        med_vol = float(np.nanmedian(train["vol_20"].astype(float).values)) if "vol_20" in train else np.nan
        self.vol_scale = 1.0 / np.sqrt(252.0) if (not np.isnan(med_vol) and med_vol > 0.08) else 1.0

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
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values, close)

    def _build_vix(self, data: pd.DataFrame) -> None:
        if "mk_vix" not in data:
            self.vix_dates = np.array([], dtype="datetime64[ns]")
            self.vix_vals = np.array([], dtype=float)
            return
        v = data[["date", "mk_vix"]].copy()
        v["date"] = pd.to_datetime(v["date"])
        v["mk_vix"] = v["mk_vix"].astype(float)
        v = v.dropna(subset=["mk_vix"])
        s = v.groupby("date")["mk_vix"].first().sort_index()
        self.vix_dates = s.index.values
        self.vix_vals = s.values.astype(float)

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
        d, v, close = hist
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

    def _spy_rv_pct(self, date) -> float:
        hist = self.vol_hist.get(self.SPY)
        if hist is None:
            return np.nan
        d, v, _ = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < 0:
            return np.nan
        return float(v[idx]) * np.sqrt(252.0) * 100.0

    def _iv_rank(self, date, vix_now) -> float:
        k = int(np.searchsorted(self.vix_dates, date, side="left"))
        past = self.vix_vals[max(0, k - (self.IVR_WINDOW - 1)):k]
        if len(past) + 1 < self.IVR_MIN_HIST:
            return np.nan
        allv = np.append(past, vix_now)
        lo, hi = float(np.min(allv)), float(np.max(allv))
        if hi <= lo:
            return np.nan
        return (vix_now - lo) / (hi - lo)

    def _deflow_ok(self, date, vix_now) -> bool:
        if vix_now is None or np.isnan(vix_now):
            return False
        rv = self._spy_rv_pct(date)
        if np.isnan(rv) or vix_now < rv + self.VRP_MARGIN:
            return False
        ivr = self._iv_rank(date, vix_now)
        return bool(not np.isnan(ivr) and ivr >= self.IVR_MIN)

    def _raw_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p_full = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        if self.has_recent:
            p_rec = self.clf_recent.predict_proba(rows[FEATURES])[:, 1].astype(float)
            p_lgb = (1.0 - self.RECENT_WEIGHT) * p_full + self.RECENT_WEIGHT * p_rec
        else:
            p_lgb = p_full
        p_lr = self.lr.predict_proba(self._X(rows))[:, 1].astype(float)
        return np.clip(self.LGB_WEIGHT * p_lgb + (1.0 - self.LGB_WEIGHT) * p_lr, 0.0, 1.0)

    def _p_trend(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)

        def col(c):
            return rows[c].astype(float).values if c in rows else np.full(n, np.nan)

        vol = col("vol_20") * self.vol_scale
        vol = np.where(np.isnan(vol) | (vol <= 1e-5), np.nan, vol)
        z1 = col("ret_20") / (vol * np.sqrt(20.0))
        z2 = col("gap_sma50") / (vol * np.sqrt(50.0))
        z3 = col("sma10_vs_50") / (vol * np.sqrt(30.0))
        Z = np.vstack([z1, z2, z3])
        Z = np.where(np.isfinite(Z), Z, np.nan)
        cnt = np.sum(~np.isnan(Z), axis=0)
        z = np.where(cnt > 0, np.nansum(Z, axis=0) / np.maximum(cnt, 1), 0.0)
        z = np.clip(z, -6.0, 6.0)
        return 1.0 / (1.0 + np.exp(-self.TREND_K * z))

    def _trend_lift(self, rows: pd.DataFrame, p: np.ndarray) -> np.ndarray:
        syms = rows["symbol"].values
        tech = np.isin(syms, np.array(self.TECH))
        if not tech.any():
            return p
        p_tr = self._p_trend(rows)
        gap = rows["gap_sma50"].astype(float).values if "gap_sma50" in rows else np.full(len(p), np.nan)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(len(p), np.nan)
        out = p.copy()
        for i in range(len(p)):
            if not tech[i]:
                continue
            if not (self.BAND_LO <= p[i] < self.BAND_HI):
                continue
            if np.isnan(gap[i]) or gap[i] <= 0.0:
                continue
            if not (p_tr[i] > self.TREND_MIN):
                continue
            if self.VIX_MAX is not None and (np.isnan(vix[i]) or vix[i] > self.VIX_MAX):
                continue
            out[i] = (1.0 - self.TREND_W) * p[i] + self.TREND_W * p_tr[i]
        return np.clip(out, 0.0, 1.0)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self._trend_lift(rows, self._raw_proba(rows))
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == self.SPY and not self._deflow_ok(dates[i], vix[i]):
                p[i] = 0.5
                continue
            if self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
                continue
            if not np.isnan(crash[i]) and crash[i] >= self.CRASH_X and p[i] > 0.5:
                p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
