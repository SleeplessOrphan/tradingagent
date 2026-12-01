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
    name = "calm_spy_vix16_trend"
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
    NEUTRAL = 0.46
    HURDLE = 0.512
    TECH_VOL_T = 0.28
    TECH_VIX_T = 20.0

    # calm SPY sidecar: SPY close above its SMA, rising SMA, and VIX below a tighter ceiling
    SIDE_SMA = 50
    SIDE_VIX_T = 16.0          # stronger filter variant (VIX < 16)
    SIDE_TREND = True          # SMA50 must be rising over the lag window
    SIDE_TREND_LAG = 10
    SIDE_COOLDOWN = 15         # trading days between sidecar entries (approximates max 1 open SPY)
    SIDE_P = 0.9               # bullish sentinel probability for sidecar entries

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
        self.side_dates = np.array([], dtype="datetime64[ns]")
        self.side_fire = np.array([], dtype=bool)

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
        self._build_sidecar(data)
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

    def _build_sidecar(self, data: pd.DataFrame) -> None:
        # Causal SPY regime: calm(t) depends only on closes and VIX up to t.
        # fire(t) depends only on calm up to t and earlier fires.
        self.side_dates = np.array([], dtype="datetime64[ns]")
        self.side_fire = np.array([], dtype=bool)
        if "mk_vix" not in data:
            return
        spy = data[data["symbol"] == self.SPY]
        if len(spy) == 0:
            return
        s = spy[["date", "close", "mk_vix"]].copy()
        s["date"] = pd.to_datetime(s["date"])
        s = s.sort_values("date").drop_duplicates("date")
        close = s["close"].astype(float).values
        vix = s["mk_vix"].astype(float).values
        sma = pd.Series(close).rolling(self.SIDE_SMA, min_periods=self.SIDE_SMA).mean().values
        calm = (close > sma) & (vix < self.SIDE_VIX_T)
        if self.SIDE_TREND:
            lag = self.SIDE_TREND_LAG
            if len(sma) > lag:
                sma_lag = np.r_[np.full(lag, np.nan), sma[:-lag]]
            else:
                sma_lag = np.full(len(sma), np.nan)
            calm = calm & (sma > sma_lag)
        fire = np.zeros(len(calm), dtype=bool)
        last = -10 ** 9
        for i in range(1, len(calm)):
            if calm[i] and (not calm[i - 1]) and (i - last) > self.SIDE_COOLDOWN:
                fire[i] = True
                last = i
        self.side_dates = s["date"].values.astype("datetime64[ns]")
        self.side_fire = fire

    def _side_fire(self, date) -> bool:
        if len(self.side_dates) == 0:
            return False
        idx = int(np.searchsorted(self.side_dates, date, side="right")) - 1
        if idx < 0 or self.side_dates[idx] != date:
            return False
        return bool(self.side_fire[idx])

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
        """Annualised 20-day realised vol as of the row date (causal)."""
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

    def _tech_stressed(self, sym, date, v) -> bool:
        ann = self._sym_vol_ann(sym, date)
        vol_hi = (not np.isnan(ann)) and ann > self.TECH_VOL_T
        vix_hi = (v is not None) and (not np.isnan(v)) and v > self.TECH_VIX_T
        return bool(vol_hi or vix_hi)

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
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        out = np.full(n, self.NEUTRAL, dtype=float)
        for i in range(n):
            sym = syms[i]
            date = dates[i]
            v = float(vix[i])
            p = float(p_raw[i])
            # calm SPY sidecar entry (small, single-position style entry)
            if sym == self.SPY and self._side_fire(date):
                out[i] = self.SIDE_P
                continue
            # champion SPY path only under the deflow volatility-premium gate
            if sym == self.SPY and not self._deflow_ok(date, v):
                continue
            if sym in self.TECH:
                thr = self.BASE_UP if self._tech_stressed(sym, date, v) else self.HURDLE
            else:
                thr = self.CHAMP_UP
            if p < thr:
                continue
            if self._stand_aside(sym, date):
                continue
            out[i] = p
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(str(s), d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
