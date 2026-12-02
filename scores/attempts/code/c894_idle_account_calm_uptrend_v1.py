from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


# Variant A (medium): idle-account calm-uptrend SPY overlay as specified by the planner.
# NOTE: the strategy dict is global, so a SPY-only debit spread with 0.5% risk cannot be
# expressed; the overlay trade uses the champion's single-call settings. "Zero open
# positions" is approximated causally: no trade signal from any symbol on the current
# date or the previous IDLE_LOOKBACK processed dates.
class Challenger:
    strategy = {'structure': 'single', 'up_threshold': 0.5, 'hold_days': 15, 'stop_loss_pct': 0.5,
                'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02,
                'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "idle_calm_spy_overlay_med"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    PCT_Q_RECOVER = 0.82
    RET_WINDOW = 60
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"

    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

    SPY = "SPY"
    VRP_MARGIN = 2.0
    IVR_MIN = 0.40
    IVR_WINDOW = 252
    IVR_MIN_HIST = 60

    TECH = ("AAPL", "MSFT", "NVDA")
    BASE_UP = 0.5
    CHAMP_UP = 0.58
    DOWN_T = 0.42
    NEUTRAL = 0.46
    HURDLE = 0.512
    TECH_VOL_T = 0.28
    TECH_VIX_T = 20.0

    # idle calm-uptrend overlay
    OV_SMA = 50
    OV_RET = 20
    OV_RET_MIN = 0.0
    OV_VIX_MAX = 17.0
    OV_TERM_MAX = 1.0
    OV_RV_MAX = None          # optional cap on SPY annualised realised vol
    IDLE_LOOKBACK = 15        # processed dates with no signal required (= hold_days)
    OV_P = 0.56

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
        self.sig_cache = {}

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

    def _sym_vol_ann(self, sym, date) -> float:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return np.nan
        d, v, _ = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < 0:
            return np.nan
        val = float(v[idx])
        if np.isnan(val):
            return np.nan
        return val * np.sqrt(252.0)

    def _spy_rv_pct(self, date) -> float:
        ann = self._sym_vol_ann(self.SPY, date)
        if np.isnan(ann):
            return np.nan
        return ann * 100.0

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

    def _champion_p(self, sym, date, v, crash, pi) -> float:
        if sym == self.SPY and not self._deflow_ok(date, v):
            return self.NEUTRAL
        if not np.isnan(crash) and crash > 0:
            return self.NEUTRAL
        if self._stand_aside(sym, date):
            return self.NEUTRAL
        if pi >= self.BASE_UP:
            thr = self.CHAMP_UP
            if sym in self.TECH:
                vol = self._sym_vol_ann(sym, date)
                jumpy = (not np.isnan(vol) and vol > self.TECH_VOL_T) or \
                        (v is not None and not np.isnan(v) and v > self.TECH_VIX_T)
                thr = self.HURDLE if jumpy else self.CHAMP_UP
            if pi < thr:
                return self.NEUTRAL
        return pi

    def _is_signal(self, p) -> bool:
        return bool(p >= self.BASE_UP or p <= self.DOWN_T)

    def _spy_calm_uptrend(self, date, vix, term) -> bool:
        if vix is None or np.isnan(vix) or vix >= self.OV_VIX_MAX:
            return False
        if term is None or np.isnan(term) or term >= self.OV_TERM_MAX:
            return False
        hist = self.vol_hist.get(self.SPY)
        if hist is None:
            return False
        d, v, close = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        need = max(self.OV_SMA, self.OV_RET)
        if idx < need:
            return False
        c = close[idx]
        win = close[idx - self.OV_SMA + 1:idx + 1]
        c0 = close[idx - self.OV_RET]
        if np.isnan(c) or np.any(np.isnan(win)) or np.isnan(c0) or c0 <= 0:
            return False
        if c <= float(np.mean(win)):
            return False
        if c / c0 - 1.0 <= self.OV_RET_MIN:
            return False
        if self.OV_RV_MAX is not None:
            rv = self._sym_vol_ann(self.SPY, date)
            if np.isnan(rv) or rv >= self.OV_RV_MAX:
                return False
        return True

    def _idle_before(self, date) -> bool:
        past = sorted(k for k in self.sig_cache if k < date)
        recent = past[-self.IDLE_LOOKBACK:]
        return not any(self.sig_cache[k] for k in recent)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self._raw_proba(rows).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = np.array([str(s) for s in rows["symbol"].values])
        n = len(p)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        term = rows["mk_vix_term"].astype(float).values if "mk_vix_term" in rows else np.full(n, np.nan)
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(n, np.nan)
        for i in range(n):
            p[i] = self._champion_p(syms[i], dates[i], vix[i], crash[i], float(p[i]))

        if n == 0:
            return p
        udates = np.unique(dates)
        # drop cached entries at/after the earliest date in this call so results depend only on the past
        first = udates[0]
        for k in [k for k in self.sig_cache if k >= first]:
            del self.sig_cache[k]
        for dt in udates:
            idx = np.where(dates == dt)[0]
            any_sig = any(self._is_signal(p[i]) for i in idx)
            spy_idx = [i for i in idx if syms[i] == self.SPY]
            if spy_idx and not any_sig and self._idle_before(dt):
                i = spy_idx[0]
                if self._spy_calm_uptrend(dt, vix[i], term[i]):
                    p[i] = self.OV_P
                    any_sig = True
            self.sig_cache[dt] = bool(any_sig)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
