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
    name = "spy_calm_relax_strong"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    PCT_Q_RECOVER = 0.82
    RET_WINDOW = 60
    MIN_HIST = 50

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
    DOWN = 0.42
    NEUTRAL = 0.46
    HURDLE = 0.512
    TECH_VOL_T = 0.28
    TECH_VIX_T = 20.0

    # stronger filtering: very calm VIX, bigger vol premium, higher IV rank and model edge,
    # and a fully stacked trend (close > SMA20 > SMA50)
    RELAX_VIX = 15.0
    RELAX_VRP = 1.0
    RELAX_IVR = 0.20
    RELAX_P = 0.510
    RELAX_GAP = 15
    RELAX_STACK = True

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
        self.spy_dates = np.array([], dtype="datetime64[ns]")
        self.spy_entry = np.array([], dtype=bool)
        self.spy_mark = np.array([], dtype=bool)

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
        self._build_spy_entries(data)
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
            cs = g["close"].astype(float)
            sma20 = cs.rolling(20, min_periods=20).mean().values
            sma50 = cs.rolling(50, min_periods=50).mean().values
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values, cs.values, sma20, sma50)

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

    def _build_spy_entries(self, data: pd.DataFrame) -> None:
        g = data[data["symbol"] == self.SPY]
        if len(g) == 0:
            self.spy_dates = np.array([], dtype="datetime64[ns]")
            self.spy_entry = np.array([], dtype=bool)
            self.spy_mark = np.array([], dtype=bool)
            return
        g = g.sort_values("date").drop_duplicates(subset=["date"], keep="last")
        d = pd.to_datetime(g["date"]).values
        p = self._raw_proba(g)
        vix = g["mk_vix"].astype(float).values if "mk_vix" in g else np.full(len(g), np.nan)
        entry = np.zeros(len(g), dtype=bool)
        mark = np.zeros(len(g), dtype=bool)
        last = -10 ** 9
        for k in range(len(g)):
            date, v, pi = d[k], vix[k], float(p[k])
            if self._deflow_ok(date, v):
                out = self._base_rule(self.SPY, date, v, pi)
                if out >= self.BASE_UP:
                    mark[k] = True
                    last = k
            else:
                if k - last >= self.RELAX_GAP and self._relax_flag(date, v, pi):
                    entry[k] = True
                    mark[k] = True
                    last = k
        self.spy_dates = d
        self.spy_entry = entry
        self.spy_mark = mark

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
        d, v, close = hist[0], hist[1], hist[2]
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
        d, v = hist[0], hist[1]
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

    def _calm_uptrend(self, date) -> bool:
        hist = self.vol_hist.get(self.SPY)
        if hist is None:
            return False
        d, _, close, sma20, sma50 = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < 0:
            return False
        c, s20, s50 = close[idx], sma20[idx], sma50[idx]
        if np.isnan(c) or np.isnan(s20) or np.isnan(s50):
            return False
        if self.RELAX_STACK and not s20 > s50:
            return False
        return bool(c > s50 and c > s20)

    def _relax_flag(self, date, vix_now, pi) -> bool:
        if pi < self.RELAX_P:
            return False
        if vix_now is None or np.isnan(vix_now) or vix_now >= self.RELAX_VIX:
            return False
        if not self._calm_uptrend(date):
            return False
        rv = self._spy_rv_pct(date)
        if np.isnan(rv) or vix_now - rv < self.RELAX_VRP:
            return False
        ivr = self._iv_rank(date, vix_now)
        if np.isnan(ivr) or ivr < self.RELAX_IVR:
            return False
        if self._stand_aside(self.SPY, date):
            return False
        return True

    def _relax_entry(self, date, vix_now, pi) -> bool:
        n = len(self.spy_dates)
        k = int(np.searchsorted(self.spy_dates, date, side="left"))
        if k < n and self.spy_dates[k] == date:
            return bool(self.spy_entry[k])
        if not self._relax_flag(date, vix_now, pi):
            return False
        prev = np.nonzero(self.spy_mark[:k])[0]
        if len(prev) == 0:
            return True
        return bool(k - int(prev[-1]) >= self.RELAX_GAP)

    def _base_rule(self, sym, date, v, pi) -> float:
        if self._stand_aside(sym, date):
            return self.NEUTRAL
        if sym in self.TECH:
            if pi >= self.BASE_UP:
                vol = self._sym_vol_ann(sym, date)
                high = (not np.isnan(vol) and vol > self.TECH_VOL_T) or \
                       (v is not None and not np.isnan(v) and v > self.TECH_VIX_T)
                if high and pi < self.HURDLE:
                    return self.NEUTRAL
                return pi
            return pi if pi <= self.DOWN else self.NEUTRAL
        if pi >= self.CHAMP_UP or pi <= self.DOWN:
            return pi
        return self.NEUTRAL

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
        n = len(p)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        for i in range(n):
            sym = str(syms[i])
            date = dates[i]
            v = vix[i]
            pi = float(p[i])
            if sym == self.SPY and not self._deflow_ok(date, v):
                if self._relax_entry(date, v, pi):
                    p[i] = max(pi, self.BASE_UP)
                else:
                    p[i] = self.NEUTRAL
                continue
            p[i] = self._base_rule(sym, date, v, pi)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
