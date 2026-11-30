"""Challenger: v13 champion plus a small calm-uptrend SPY call (variant C, strict filter).

Everything the champion does is kept: the 92/8 LightGBM/LR blend, the 70/30 full/recent LightGBM mix,
the trailing-vol stand-aside, the crash-search skip, OTM single options, and SPY trading on the model's
own signal when the Deflow gate holds.

New: when the Deflow gate does not hold, SPY gets a bullish signal on a calm uptrend. This variant uses
stricter cut-offs than the spec and adds two trend checks, so it trades less often:
  - SPY close > SPY 50-day SMA
  - SPY 10-day SMA > SPY 50-day SMA
  - SPY close above its level 20 trading days earlier
  - SPY 20-day realised vol percentile over 252 days < 0.40
  - VIX 252-day IV rank < 0.30
  - the crash-search filter is not active
After a calm signal, the next one can come 15 trading days later (= hold_days).

What could not be implemented as specified:
  - Per-symbol strategy overrides are not possible, because `strategy` is one class-level dict. The calm
    SPY call therefore uses the champion's single-option settings for every symbol.
  - The spec's P(up) = 0.55 sits below the 0.58 entry threshold and would never trade, so the signal is
    emitted at 0.60.
  - The model cannot see open positions. "No open SPY position" is approximated with a deterministic
    virtual-position walk over past SPY history (the 15-day cooldown above)."""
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
    name = "v13_spy_calm_uptrend_call_c"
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

    # Deflow SPY gate
    SPY = "SPY"
    VRP_MARGIN = 2.0
    IVR_MIN = 0.40
    IVR_WINDOW = 252
    IVR_MIN_HIST = 60

    # calm-uptrend SPY call (strict)
    CALM_P = 0.60
    CALM_SMA = 50
    CALM_RV_PCT_MAX = 0.40
    CALM_RV_PCT_WINDOW = 252
    CALM_RV_MIN_HIST = 60
    CALM_IVR_MAX = 0.30
    CALM_COOLDOWN = 15
    CALM_REQUIRE_SMA10 = True
    CALM_REQUIRE_RET20 = True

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
        self.calm_dates = set()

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
        self.fitted = True
        self._build_vol(data)
        self._build_vix(data)
        self._build_calm(data)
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

    def _build_calm(self, data: pd.DataFrame) -> None:
        """Walk SPY history in date order and mark the dates that open a calm-uptrend call.
        Each date only uses information up to and including that date."""
        self.calm_dates = set()
        g = data[data["symbol"] == self.SPY]
        if len(g) == 0:
            return
        g = g.sort_values("date")
        d = pd.to_datetime(g["date"]).values
        close = g["close"].astype(float).values
        vol = g["ret_1"].astype(float).rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std().values
        sma = pd.Series(close).rolling(self.CALM_SMA, min_periods=self.CALM_SMA).mean().values
        sma10 = pd.Series(close).rolling(10, min_periods=10).mean().values
        crash = g[self.CRASH_COL].astype(float).values if self.CRASH_COL in g else np.full(len(g), np.nan)
        vixs = g["mk_vix"].astype(float).values if "mk_vix" in g else np.full(len(g), np.nan)
        next_ok = 0
        for k in range(len(d)):
            if k < next_ok:
                continue
            c, s, cv = close[k], sma[k], vol[k]
            if np.isnan(c) or np.isnan(s) or np.isnan(cv) or c <= s:
                continue
            if self.CALM_REQUIRE_SMA10 and (np.isnan(sma10[k]) or sma10[k] <= s):
                continue
            if self.CALM_REQUIRE_RET20:
                if k < 20 or np.isnan(close[k - 20]) or close[k] <= close[k - 20]:
                    continue
            w = vol[max(0, k - self.CALM_RV_PCT_WINDOW + 1):k + 1]
            w = w[~np.isnan(w)]
            if len(w) < self.CALM_RV_MIN_HIST:
                continue
            if float(np.mean(w <= cv)) >= self.CALM_RV_PCT_MAX:
                continue
            vx = vixs[k]
            if np.isnan(vx):
                continue
            ivr = self._iv_rank(d[k], vx)
            if np.isnan(ivr) or ivr >= self.CALM_IVR_MAX:
                continue
            cr = crash[k]
            if not np.isnan(cr) and cr >= self.CRASH_X:
                continue
            if self._deflow_ok(d[k], vx):
                continue
            self.calm_dates.add(int(np.datetime64(d[k], "ns").astype(np.int64)))
            next_ok = k + self.CALM_COOLDOWN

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

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self._raw_proba(rows).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            sym, d = syms[i], dates[i]
            crash_on = (not np.isnan(crash[i])) and crash[i] >= self.CRASH_X
            if sym == self.SPY:
                if self._deflow_ok(d, vix[i]) and not self._stand_aside(sym, d):
                    if crash_on and p[i] > 0.5:
                        p[i] = 0.5
                else:
                    key = int(np.datetime64(d, "ns").astype(np.int64))
                    p[i] = self.CALM_P if (key in self.calm_dates and not crash_on) else 0.5
                continue
            if self._stand_aside(sym, d):
                p[i] = 0.5
                continue
            if crash_on and p[i] > 0.5:
                p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
