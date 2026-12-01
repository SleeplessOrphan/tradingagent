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
    # Strategy: single long options only. The SPY overlay is gated inside predict_proba
    # (rows that fail a gate get the neutral value 0.46, which produces no trade).
    # Per-symbol sizing (0.5% for SPY) and the one-SPY-position cap are not expressible
    # through the shared strategy dict, so SPY uses the global settings here.
    strategy = {'structure': 'single', 'direction': 'long_only', 'up_threshold': 0.5,
                'down_threshold': 0.42, 'hold_days': 15, 'stop_loss_pct': 0.5,
                'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02,
                'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "calm_spy_overlay_a"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    PCT_Q_RECOVER = 0.82
    RET_WINDOW = 60
    MIN_HIST = 50
    SMA_WINDOW = 50

    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

    SPY = "SPY"
    VRP_MARGIN = 2.0
    IVR_MIN = 0.40
    IVR_WINDOW = 252
    IVR_MIN_HIST = 60

    TECH = ("AAPL", "MSFT", "NVDA", "QQQ")
    BASE_UP = 0.5          # base threshold for tech symbols in low vol
    CHAMP_UP = 0.58        # threshold for all other symbols and SPY deflow gate
    NEUTRAL = 0.46         # probability value that produces no trade
    NEUTRAL_CHECK = 0.46
    HURDLE = 0.505         # high-vol hurdle for tech symbols (weakest variant)
    TECH_VOL_T = 0.28
    TECH_VIX_T = 20.0

    # SPY calm overlay: VIX below SPY_VIX_MAX and SPY close above its 50-day SMA
    SPY_VIX_MAX = 18.0
    CALM_UP = 0.50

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
        self.spy_sma = np.array([], dtype=float)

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
        self._build_spy(data)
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

    def _build_spy(self, data: pd.DataFrame) -> None:
        # causal 50-day SMA of SPY closes: value at date d uses only closes up to d
        g = data.loc[data["symbol"] == self.SPY, ["date", "close"]].copy()
        if g.empty:
            self.spy_dates = np.array([], dtype="datetime64[ns]")
            self.spy_sma = np.array([], dtype=float)
            return
        g["date"] = pd.to_datetime(g["date"])
        g = g.sort_values("date").drop_duplicates("date")
        g["sma"] = g["close"].astype(float).rolling(self.SMA_WINDOW, min_periods=self.SMA_WINDOW).mean()
        self.spy_dates = g["date"].values
        self.spy_sma = g["sma"].values.astype(float)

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

    def _spy_calm(self, date, vix_now, close_now) -> bool:
        if vix_now is None or np.isnan(vix_now) or vix_now >= self.SPY_VIX_MAX:
            return False
        if close_now is None or np.isnan(close_now):
            return False
        k = int(np.searchsorted(self.spy_dates, date, side="right")) - 1
        if k < 0:
            return False
        sma = self.spy_sma[k]
        if np.isnan(sma):
            return False
        return bool(close_now > sma)

    def _high_vol(self, sym, date, vix_now) -> bool:
        ann = self._sym_vol_ann(sym, date)
        if not np.isnan(ann) and ann >= self.TECH_VOL_T:
            return True
        return bool(vix_now is not None and not np.isnan(vix_now) and vix_now >= self.TECH_VIX_T)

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
        p_raw = self._raw_proba(rows)
        n = len(p_raw)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].astype(str).values
        closes = rows["close"].astype(float).values if "close" in rows else np.full(n, np.nan)
        vixs = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        out = np.full(n, self.NEUTRAL, dtype=float)
        for i in range(n):
            sym = syms[i]
            date = dates[i]
            vix = float(vixs[i])
            p = float(p_raw[i])
            if self._stand_aside(sym, date):
                continue
            if sym == self.SPY:
                calm = self._spy_calm(date, vix, float(closes[i]))
                deflow = self._deflow_ok(date, vix)
                if calm and p >= self.CALM_UP:
                    pass
                elif deflow and p >= self.CHAMP_UP:
                    pass
                else:
                    continue
            elif sym in self.TECH:
                thr = self.HURDLE if self._high_vol(sym, date, vix) else self.BASE_UP
                if p < thr:
                    continue
            else:
                if p < self.CHAMP_UP:
                    continue
            out[i] = p
        return out

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
