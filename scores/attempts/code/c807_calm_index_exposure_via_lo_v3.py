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
    name = "calm_spy_overlay_strong"
    version = "v1"
    retrain_every = 21

    # calm-market SPY call overlay (stronger filter: tighter VIX, confirmed uptrend)
    SPY = "SPY"
    VIX_MAX = 18.0
    SMA_LONG = 50
    SMA_SHORT = 20
    TREND_FILTER = True
    SPY_P = 0.64

    # champion mapping
    VOL_WINDOW = 20
    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1
    TECH = ("AAPL", "MSFT", "NVDA")
    BASE_UP = 0.5
    CHAMP_UP = 0.58
    HURDLE = 0.512
    NEUTRAL = 0.46
    TECH_VOL_T = 0.28
    TECH_VIX_T = 20.0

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
        self.spy_dates = np.array([], dtype="datetime64[ns]")
        self.spy_close = np.array([], dtype=float)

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
        self._build_spy(data)
        return self

    def _build_vol(self, data: pd.DataFrame) -> None:
        self.vol_hist = {}
        sub = data[data["symbol"].isin(list(self.TECH))]
        for sym, g in sub.groupby("symbol"):
            g = g.sort_values("date")
            vol = (
                g["ret_1"].astype(float)
                .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
                .std()
            )
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values)

    def _build_spy(self, data: pd.DataFrame) -> None:
        g = data[data["symbol"] == self.SPY].sort_values("date")
        self.spy_dates = pd.to_datetime(g["date"]).values
        self.spy_close = g["close"].astype(float).values

    def _raw_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p_full = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        if self.has_recent:
            p_rec = self.clf_recent.predict_proba(rows[FEATURES])[:, 1].astype(float)
            p_lgb = (1.0 - self.RECENT_WEIGHT) * p_full + self.RECENT_WEIGHT * p_rec
        else:
            p_lgb = p_full
        p_lr = self.lr.predict_proba(self._X(rows))[:, 1].astype(float)
        return np.clip(self.LGB_WEIGHT * p_lgb + (1.0 - self.LGB_WEIGHT) * p_lr, 0.0, 1.0)

    def _tech_stressed(self, sym, date, vix) -> bool:
        if vix is not None and np.isfinite(vix) and vix > self.TECH_VIX_T:
            return True
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < 0:
            return False
        val = float(v[idx])
        if not np.isfinite(val):
            return False
        return bool(val * np.sqrt(252.0) > self.TECH_VOL_T)

    def _spy_calm_bull(self, date, vix) -> bool:
        """Causal: uses only SPY closes dated on or before `date`."""
        if vix is None or not np.isfinite(vix) or vix >= self.VIX_MAX:
            return False
        idx = int(np.searchsorted(self.spy_dates, date, side="right")) - 1
        if idx < 0 or idx + 1 < self.SMA_LONG:
            return False
        c = self.spy_close
        if not np.isfinite(c[idx]):
            return False
        sma_long = float(np.mean(c[idx - self.SMA_LONG + 1: idx + 1]))
        if not c[idx] > sma_long:
            return False
        if self.TREND_FILTER:
            if idx < 20 or idx + 1 < self.SMA_SHORT:
                return False
            sma_short = float(np.mean(c[idx - self.SMA_SHORT + 1: idx + 1]))
            ret20 = c[idx] / c[idx - 20] - 1.0
            return bool(sma_short > sma_long and ret20 > 0.0)
        return True

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self._raw_proba(rows)
        n = len(p)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        out = np.full(n, self.NEUTRAL, dtype=float)
        for i in range(n):
            sym = str(syms[i])
            date = dates[i]
            v = float(vix[i])
            pi = float(p[i])
            if sym == self.SPY:
                # calm-market overlay: long-call signal on SPY only when calm and in uptrend
                if self._spy_calm_bull(date, v):
                    out[i] = self.SPY_P
                continue
            if sym in self.TECH:
                thr = self.HURDLE if self._tech_stressed(sym, date, v) else self.BASE_UP
            else:
                thr = self.CHAMP_UP
            if pi >= thr:
                out[i] = pi
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
