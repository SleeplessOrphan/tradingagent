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
    strategy = {'structure': 'single', 'up_threshold': 0.5, 'hold_days': 15, 'stop_loss_pct': 0.5,
                'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02,
                'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "chop_gated_symcap2_tot5"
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

    # ---- regime-gated concentration overlay ----
    TRADE_UP = 0.5          # strategy up_threshold
    TRADE_DOWN = 0.42       # strategy down_threshold (default)
    HOLD = 15               # strategy hold_days (trading days)
    SYM_CAP = 2             # max concurrent positions per symbol in choppy regime (2 x 2.18% = 4.36%)
    TOTAL_CAP = 5           # max concurrent positions in total in choppy regime (5 x 2.18% = 10.9%)
    CHOP_SMA = 20
    CHOP_SMA_BUFFER = 0.0
    CHOP_VP_T = 0.60
    CHOP_VP_WINDOW = 252
    CHOP_VP_MIN = 60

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
        self._sym_rows = {}
        self._eff_cache = {}
        self._chop_cache = {}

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
        self._build_sym_rows(data)
        self._eff_cache = {}
        self._chop_cache = {}
        return self

    def _build_sym_rows(self, data: pd.DataFrame) -> None:
        cols = ["date", "symbol"] + list(FEATURES)
        for c in ("mk_vix", self.CRASH_COL):
            if c in data and c not in cols:
                cols.append(c)
        sub = data[cols].copy()
        sub["date"] = pd.to_datetime(sub["date"])
        self._sym_rows = {}
        for sym, g in sub.groupby("symbol"):
            g = g.sort_values("date").drop_duplicates(subset=["date"], keep="last")
            self._sym_rows[sym] = g.reset_index(drop=True)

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

    def _gated(self, rows: pd.DataFrame) -> np.ndarray:
        """Champion forecast + per-symbol gating (no concentration overlay)."""
        p = self._raw_proba(rows).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        n = len(p)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(n, np.nan)
        for i in range(n):
            sym = str(syms[i])
            date = dates[i]
            v = vix[i]
            pi = float(p[i])
            if sym == self.SPY and not self._deflow_ok(date, v):
                p[i] = self.NEUTRAL
                continue
            if not np.isnan(crash[i]) and crash[i] >= 1.0:
                p[i] = self.NEUTRAL
                continue
            if self._stand_aside(sym, date):
                p[i] = self.NEUTRAL
                continue
            if sym in self.TECH:
                vol = self._sym_vol_ann(sym, date)
                hot = (not np.isnan(vol) and vol >= self.TECH_VOL_T) or (not np.isnan(v) and v >= self.TECH_VIX_T)
                thr = self.HURDLE if hot else self.BASE_UP
            else:
                thr = self.CHAMP_UP
            if self.TRADE_DOWN < pi < thr:
                p[i] = self.NEUTRAL
        return p

    # ---------------- regime + concentration overlay ----------------
    def _choppy(self, date) -> bool:
        key = np.datetime64(date, "ns")
        if key in self._chop_cache:
            return self._chop_cache[key]
        res = False
        hist = self.vol_hist.get(self.SPY)
        if hist is not None:
            d, v, close = hist
            idx = int(np.searchsorted(d, key, side="right")) - 1
            if idx >= self.CHOP_SMA - 1:
                c = close[idx - self.CHOP_SMA + 1: idx + 1]
                c = c[~np.isnan(c)]
                cur = close[idx]
                if len(c) >= self.CHOP_SMA // 2 and not np.isnan(cur):
                    if cur < float(np.mean(c)) * (1.0 - self.CHOP_SMA_BUFFER):
                        res = True
            if not res and idx >= 0:
                cv = v[idx]
                w = v[max(0, idx - self.CHOP_VP_WINDOW + 1): idx + 1]
                w = w[~np.isnan(w)]
                if not np.isnan(cv) and len(w) >= self.CHOP_VP_MIN:
                    if float(np.mean(w <= cv)) > self.CHOP_VP_T:
                        res = True
        self._chop_cache[key] = res
        return res

    def _is_trade(self, p) -> bool:
        return bool(p >= self.TRADE_UP or p <= self.TRADE_DOWN)

    def _sym_effective(self, sym):
        if sym in self._eff_cache:
            return self._eff_cache[sym]
        g = self._sym_rows.get(sym)
        if g is None or len(g) == 0:
            out = (np.array([], dtype="datetime64[ns]"), np.array([], dtype=bool))
            self._eff_cache[sym] = out
            return out
        p = self._gated(g)
        d = g["date"].values
        n = len(p)
        eff = np.zeros(n, dtype=bool)
        win = max(1, self.HOLD - 1)
        for t in range(n):
            if not self._is_trade(float(p[t])):
                continue
            if self._choppy(d[t]):
                lo = max(0, t - win)
                if int(eff[lo:t].sum()) >= self.SYM_CAP:
                    continue
            eff[t] = True
        out = (d, eff)
        self._eff_cache[sym] = out
        return out

    def _open_count(self, sym, date) -> int:
        d, eff = self._sym_effective(sym)
        if len(d) == 0:
            return 0
        k = int(np.searchsorted(d, np.datetime64(date, "ns"), side="left"))
        win = max(1, self.HOLD - 1)
        return int(eff[max(0, k - win):k].sum())

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self._gated(rows)
        dates = pd.to_datetime(rows["date"]).values
        syms = np.array([str(s) for s in rows["symbol"].values])
        for date in np.unique(dates):
            if not self._choppy(date):
                continue
            idxs = np.where(dates == date)[0]
            universe = sorted(set(syms[idxs].tolist()))
            counts = {s: self._open_count(s, date) for s in universe}
            cands = []
            for i in idxs:
                if not self._is_trade(float(p[i])):
                    continue
                if counts.get(syms[i], 0) >= self.SYM_CAP:
                    p[i] = self.NEUTRAL
                else:
                    cands.append(int(i))
            allowed = max(0, self.TOTAL_CAP - int(sum(counts.values())))
            cands.sort(key=lambda j: (-abs(float(p[j]) - 0.5), syms[j]))
            for j in cands[allowed:]:
                p[j] = self.NEUTRAL
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
