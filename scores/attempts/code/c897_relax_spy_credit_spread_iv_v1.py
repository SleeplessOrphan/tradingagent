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
    name = "spy_calm_relax_mid"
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

    # calm-uptrend relaxed SPY entry
    CALM_SMA = 50
    CALM_VOL = 0.14
    CALM_SMA_FAST = 0          # 0 = no fast-SMA requirement
    RELAX_MARGIN = 1.0
    RELAX_IVR = 0.20
    RELAX_UP = 0.50
    MAX_OTHER = 4              # relaxed entry only if fewer other signals today
    SPY_COOLDOWN = 15          # no SPY signal in this many prior days (proxy for open SPY position)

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
        self.spy_sig_dates = np.array([], dtype="datetime64[ns]")
        self.spy_sig = np.array([], dtype=bool)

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
        self._build_spy_signals(data)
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

    def _build_spy_signals(self, data: pd.DataFrame) -> None:
        """Per SPY date: would SPY have signalled (strict or relaxed path)? Used only for past dates."""
        self.spy_sig_dates = np.array([], dtype="datetime64[ns]")
        self.spy_sig = np.array([], dtype=bool)
        spy = data[data["symbol"] == self.SPY]
        if len(spy) == 0:
            return
        spy = spy.sort_values("date")
        p = self._raw_proba(spy)
        dts = pd.to_datetime(spy["date"]).values
        vix = spy["mk_vix"].astype(float).values if "mk_vix" in spy else np.full(len(spy), np.nan)
        sig = np.zeros(len(spy), dtype=bool)
        for i in range(len(spy)):
            d, v, pi = dts[i], vix[i], float(p[i])
            if self._stand_aside(self.SPY, d):
                continue
            strict = self._deflow_ok(d, v) and pi >= self.CHAMP_UP
            relaxed = (pi >= self.RELAX_UP and self._calm_uptrend(d)
                       and self._deflow_relaxed(d, v))
            sig[i] = bool(strict or relaxed)
        self.spy_sig_dates = dts
        self.spy_sig = sig

    def _recent_spy(self, date) -> bool:
        if len(self.spy_sig_dates) == 0:
            return False
        k = int(np.searchsorted(self.spy_sig_dates, date, side="left"))
        return bool(np.any(self.spy_sig[max(0, k - self.SPY_COOLDOWN):k]))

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

    def _deflow_check(self, date, vix_now, margin, ivr_min) -> bool:
        if vix_now is None or np.isnan(vix_now):
            return False
        rv = self._spy_rv_pct(date)
        if np.isnan(rv) or vix_now < rv + margin:
            return False
        ivr = self._iv_rank(date, vix_now)
        return bool(not np.isnan(ivr) and ivr >= ivr_min)

    def _deflow_ok(self, date, vix_now) -> bool:
        return self._deflow_check(date, vix_now, self.VRP_MARGIN, self.IVR_MIN)

    def _deflow_relaxed(self, date, vix_now) -> bool:
        return self._deflow_check(date, vix_now, self.RELAX_MARGIN, self.RELAX_IVR)

    def _calm_uptrend(self, date) -> bool:
        hist = self.vol_hist.get(self.SPY)
        if hist is None:
            return False
        d, v, close = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < self.CALM_SMA - 1:
            return False
        win = close[idx - self.CALM_SMA + 1:idx + 1]
        if np.any(np.isnan(win)) or np.isnan(close[idx]):
            return False
        sma = float(np.mean(win))
        if not close[idx] > sma:
            return False
        if self.CALM_SMA_FAST > 0:
            fw = close[idx - self.CALM_SMA_FAST + 1:idx + 1]
            if not float(np.mean(fw)) > sma:
                return False
        vol = self._sym_vol_ann(self.SPY, date)
        return bool(not np.isnan(vol) and vol < self.CALM_VOL)

    def _raw_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p_full = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        if self.has_recent:
            p_rec = self.clf_recent.predict_proba(rows[FEATURES])[:, 1].astype(float)
            p_lgb = (1.0 - self.RECENT_WEIGHT) * p_full + self.RECENT_WEIGHT * p_rec
        else:
            p_lgb = p_full
        p_lr = self.lr.predict_proba(self._X(rows))[:, 1].astype(float)
        return np.clip(self.LGB_WEIGHT * p_lgb + (1.0 - self.LGB_WEIGHT) * p_lr, 0.0, 1.0)

    def _gate_other(self, sym, date, vix, crash, pi) -> bool:
        if self._stand_aside(sym, date):
            return False
        if not np.isnan(crash) and crash > 0:
            return False
        if sym in self.TECH:
            vol = self._sym_vol_ann(sym, date)
            hot = (not np.isnan(vol) and vol > self.TECH_VOL_T) or \
                  (not np.isnan(vix) and vix > self.TECH_VIX_T)
            thr = self.HURDLE if hot else self.BASE_UP
            return bool(pi >= thr)
        return bool(pi >= self.CHAMP_UP)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        raw = self._raw_proba(rows)
        p = np.full(len(raw), self.NEUTRAL, dtype=float)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].astype(str).values
        n = len(p)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(n, np.nan)

        other_count = {}
        spy_idx = []
        for i in range(n):
            sym, date, v, pi = syms[i], dates[i], vix[i], float(raw[i])
            if sym == self.SPY:
                spy_idx.append(i)
                continue
            if self._gate_other(sym, date, v, crash[i], pi):
                p[i] = pi
                other_count[date] = other_count.get(date, 0) + 1

        for i in spy_idx:
            date, v, pi = dates[i], vix[i], float(raw[i])
            if self._deflow_ok(date, v):
                if self._gate_other(self.SPY, date, v, crash[i], pi):
                    p[i] = pi
                continue
            # relaxed calm-uptrend entry
            if pi < self.RELAX_UP:
                continue
            if not np.isnan(crash[i]) and crash[i] > 0:
                continue
            if other_count.get(date, 0) >= self.MAX_OTHER:
                continue
            if self._stand_aside(self.SPY, date):
                continue
            if not self._calm_uptrend(date):
                continue
            if not self._deflow_relaxed(date, v):
                continue
            if self._recent_spy(date):
                continue
            p[i] = max(pi, self.BASE_UP)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
