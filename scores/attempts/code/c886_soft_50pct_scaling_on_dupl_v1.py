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
    # Duplicate-entry scaling is emulated through size_by_confidence: the emitted p_up encodes the
    # size tier (0.70/0.30 = full size, 0.60/0.40 = half size).
    strategy = {'structure': 'single', 'up_threshold': 0.5, 'hold_days': 15, 'stop_loss_pct': 0.5,
                'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02,
                'risk_per_trade_pct': 0.0218, 'max_open_positions': 6,
                'size_by_confidence': True}
    name = "dup_scale_half_cap2"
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

    SCALES = (1.0, 0.5)    # size multiplier for 1st, 2nd concurrent entry on same symbol
    HOLD = 15
    LOOK = 29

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
        self._hist = None
        self._pos = {}
        self._cache = {}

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
        self._build_hist(data)
        return self

    def _build_hist(self, data: pd.DataFrame) -> None:
        cols = ["date", "symbol"] + list(FEATURES)
        if "mk_vix" in data:
            cols.append("mk_vix")
        if self.CRASH_COL in data:
            cols.append(self.CRASH_COL)
        h = data[cols].reset_index(drop=True)
        self._hist = h
        self._cache = {}
        self._pos = {}
        d_all = pd.to_datetime(h["date"]).values.astype("datetime64[ns]").astype("int64")
        for sym, idx in h.groupby("symbol").indices.items():
            idx = np.asarray(idx)
            order = np.argsort(d_all[idx], kind="stable")
            idx = idx[order]
            self._pos[str(sym)] = (d_all[idx], idx)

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

    def _compute_signals(self, rows: pd.DataFrame) -> np.ndarray:
        """+1 bullish, -1 bearish, 0 none (champion gating, before duplicate scaling)."""
        n = len(rows)
        out = np.zeros(n, dtype=int)
        if n == 0:
            return out
        p = self._raw_proba(rows)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(n, np.nan)
        for i in range(n):
            sym = str(syms[i])
            date = dates[i]
            v = vix[i]
            pi = float(p[i])
            if sym == self.SPY and not self._deflow_ok(date, v):
                continue
            if not np.isnan(crash[i]) and crash[i] > 0:
                continue
            if self._stand_aside(sym, date):
                continue
            if sym in self.TECH:
                up_t = self.BASE_UP
                vol = self._sym_vol_ann(sym, date)
                hot = (not np.isnan(vol) and vol > self.TECH_VOL_T) or \
                      (not np.isnan(v) and v > self.TECH_VIX_T)
                if hot:
                    up_t = max(up_t, self.HURDLE)
            else:
                up_t = self.CHAMP_UP
            if pi >= up_t:
                out[i] = 1
            elif pi <= self.DOWN_T:
                out[i] = -1
        return out

    def _scale_for(self, hist_sigs, cur) -> float:
        entries = []
        L = len(hist_sigs)
        seq = list(hist_sigs) + [cur]
        for t, s in enumerate(seq):
            if s == 0:
                continue
            cnt = 0
            for j in entries:
                if t - j < self.HOLD:
                    cnt += 1
            if cnt < len(self.SCALES):
                entries.append(t)
                if t == L:
                    return float(self.SCALES[cnt])
            elif t == L:
                return 0.0
        return 0.0

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        p_out = np.full(n, self.NEUTRAL, dtype=float)
        if n == 0:
            return p_out
        cur = self._compute_signals(rows)
        dates = pd.to_datetime(rows["date"]).values.astype("datetime64[ns]").astype("int64")
        syms = [str(s) for s in rows["symbol"].values]

        # collect missing history signals
        need = []
        for i in range(n):
            if cur[i] == 0:
                continue
            ent = self._pos.get(syms[i])
            if ent is None:
                continue
            d_arr, pos = ent
            idx = int(np.searchsorted(d_arr, dates[i], side="left"))
            lo = max(0, idx - self.LOOK)
            for k in range(lo, idx):
                key = (syms[i], int(d_arr[k]))
                if key not in self._cache:
                    need.append((key, int(pos[k])))
        if need:
            uniq = {}
            for key, ps in need:
                uniq[key] = ps
            keys = list(uniq.keys())
            sub = self._hist.iloc[[uniq[k] for k in keys]]
            sg = self._compute_signals(sub)
            for k, s in zip(keys, sg):
                self._cache[k] = int(s)

        for i in range(n):
            if cur[i] == 0:
                continue
            hs = []
            ent = self._pos.get(syms[i])
            if ent is not None:
                d_arr, pos = ent
                idx = int(np.searchsorted(d_arr, dates[i], side="left"))
                lo = max(0, idx - self.LOOK)
                for k in range(lo, idx):
                    hs.append(self._cache.get((syms[i], int(d_arr[k])), 0))
            scale = self._scale_for(hs, int(cur[i]))
            if scale <= 0:
                continue
            if cur[i] > 0:
                p_out[i] = 0.5 + 0.2 * scale + 1e-4
            else:
                p_out[i] = 0.5 - 0.2 * scale - 1e-4
        return np.clip(p_out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
