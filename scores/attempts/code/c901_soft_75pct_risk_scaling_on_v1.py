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
    # size_by_confidence is used ONLY as a sizing channel: every trade signal is remapped to a
    # probability whose |p-0.5|/0.2 equals the desired risk multiplier (>=1 -> full base risk).
    strategy = {'structure': 'single', 'up_threshold': 0.5, 'hold_days': 15, 'stop_loss_pct': 0.5,
                'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02,
                'risk_per_trade_pct': 0.0218, 'max_open_positions': 6,
                'size_by_confidence': True}
    name = "dup_soft75_flat"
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
    NEUTRAL = 0.46
    HURDLE = 0.512
    TECH_VOL_T = 0.28
    TECH_VIX_T = 20.0

    # engine thresholds
    UP_T = 0.5
    DOWN_T = 0.42

    # duplicate-entry sizing
    DUP_LOOKBACK = 15          # trading days a previous signal is assumed to stay open
    DUP_MULT = 0.75            # risk multiplier for entries on a symbol with an open position
    DUP_MULT_HIVOL = 0.75      # multiplier when 20d vol > its 60d median
    VOL_MED_WINDOW = 60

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
        self._sym_data = {}
        self._flag_cache = {}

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
        self._sym_data = {}
        for sym, g in data.groupby("symbol"):
            g = g.copy()
            g["date"] = pd.to_datetime(g["date"])
            self._sym_data[str(sym)] = g.sort_values("date").reset_index(drop=True)
        self._flag_cache = {}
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
            self.vol_hist[str(sym)] = (pd.to_datetime(g["date"]).values, vol.values, close)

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

    def _vol_elevated(self, sym, date) -> bool:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v, _ = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < 0:
            return False
        cur = v[idx]
        window = v[max(0, idx - self.VOL_MED_WINDOW + 1):idx + 1]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < 20:
            return False
        return bool(cur > float(np.median(window)))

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

    def _gate(self, rows: pd.DataFrame) -> np.ndarray:
        """Champion signal logic: returns gated probabilities (NEUTRAL = no trade)."""
        p = self._raw_proba(rows).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        n = len(p)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        for i in range(n):
            sym = str(syms[i])
            date = dates[i]
            v = vix[i]
            pi = float(p[i])
            if sym == self.SPY and not self._deflow_ok(date, v):
                p[i] = self.NEUTRAL
                continue
            if self._stand_aside(sym, date):
                p[i] = self.NEUTRAL
                continue
            if sym in self.TECH:
                thr = self.BASE_UP
                va = self._sym_vol_ann(sym, date)
                if (not np.isnan(va) and va > self.TECH_VOL_T) or (not np.isnan(v) and v > self.TECH_VIX_T):
                    thr = self.HURDLE
            else:
                thr = self.CHAMP_UP
            if pi > self.DOWN_T and pi < thr:
                p[i] = self.NEUTRAL
        return p

    def _flags_for(self, sym):
        if sym in self._flag_cache:
            return self._flag_cache[sym]
        g = self._sym_data.get(sym)
        if g is None or len(g) == 0:
            res = (np.array([], dtype="datetime64[ns]"), np.array([], dtype=bool))
        else:
            gp = self._gate(g)
            flags = (gp >= self.UP_T) | (gp <= self.DOWN_T)
            res = (g["date"].values, flags.astype(bool))
        self._flag_cache[sym] = res
        return res

    def _has_open(self, sym, date) -> bool:
        d, f = self._flags_for(sym)
        if len(d) == 0:
            return False
        idx = int(np.searchsorted(d, date, side="left"))
        w = f[max(0, idx - self.DUP_LOOKBACK):idx]
        return bool(w.any())

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        g = self._gate(rows)
        out = g.copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(g)):
            pi = float(g[i])
            bull = pi >= self.UP_T
            bear = pi <= self.DOWN_T
            if not (bull or bear):
                out[i] = self.NEUTRAL
                continue
            sym = str(syms[i])
            m = 1.0
            if self._has_open(sym, dates[i]):
                m = self.DUP_MULT_HIVOL if self._vol_elevated(sym, dates[i]) else self.DUP_MULT
            if bull:
                if m >= 1.0:
                    out[i] = min(0.70 + 0.1 * (pi - 0.5), 0.99)
                else:
                    out[i] = 0.5 + 0.2 * m + 1e-6 + 1e-4 * (pi - 0.5)
            else:
                if m >= 1.0:
                    out[i] = max(0.30 - 0.1 * (0.5 - pi), 0.01)
                else:
                    out[i] = 0.5 - 0.2 * m - 1e-6 - 1e-4 * (0.5 - pi)
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
