"""Calm-index SPY call overlay (strong filter). Champion model and single-option strategy; SPY gets a
bullish override only when it is above a rising 50-day SMA, 20-day realised vol is below 14% annualised,
VIX is below 20, and the override probability is stronger (0.62). Sizing is the global champion risk,
since the strategy dict is shared across symbols."""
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
    name = "calm_spy_strong"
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

    # calm-index overlay (SPY only)
    SPY = "SPY"
    SMA_WINDOW = 50
    RV_WINDOW = 20
    CALM_RV_MAX = 0.14
    CALM_VIX_MAX = 20.0
    CALM_SLOPE = True
    BULL_P = 0.62
    UP_THR = 0.58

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
        self.spy_tab = None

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
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = g["ret_1"].astype(float).rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std()
            close = g["close"].astype(float).values
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values, close)

    def _build_spy(self, data: pd.DataFrame) -> None:
        s = data.loc[data["symbol"] == self.SPY, ["date", "close", "ret_1"]]
        if len(s) == 0:
            self.spy_tab = None
            return
        s = s.assign(date=pd.to_datetime(s["date"])).sort_values("date").drop_duplicates("date", keep="first")
        close = s["close"].astype(float)
        sma = close.rolling(self.SMA_WINDOW, min_periods=self.SMA_WINDOW).mean()
        rv = s["ret_1"].astype(float).rolling(self.RV_WINDOW, min_periods=self.RV_WINDOW).std() * np.sqrt(252.0)
        self.spy_tab = pd.DataFrame(
            {"close": close.values, "sma": sma.values, "sma_lag": sma.shift(10).values, "rv": rv.values},
            index=pd.DatetimeIndex(s["date"].values),
        )

    def _calm_mask(self, rows: pd.DataFrame) -> np.ndarray:
        n = len(rows)
        out = np.zeros(n, dtype=bool)
        spy_mask = rows["symbol"].values == self.SPY
        if self.spy_tab is None or not spy_mask.any():
            return out
        idx_rows = np.where(spy_mask)[0]
        d = pd.DatetimeIndex(pd.to_datetime(rows["date"].values[idx_rows]))
        loc = self.spy_tab.index.get_indexer(d, method="pad")
        ok = loc >= 0
        if not ok.any():
            return out
        sub = self.spy_tab.iloc[loc[ok]]
        close = sub["close"].values.astype(float)
        sma = sub["sma"].values.astype(float)
        sma_lag = sub["sma_lag"].values.astype(float)
        rv = sub["rv"].values.astype(float)
        with np.errstate(invalid="ignore"):
            cond = (close > sma) & (rv < self.CALM_RV_MAX)
            if self.CALM_SLOPE:
                cond &= sma > sma_lag
            if self.CALM_VIX_MAX is not None and "mk_vix" in rows:
                vix = rows["mk_vix"].values[idx_rows][ok].astype(float)
                cond &= vix < self.CALM_VIX_MAX
        out[idx_rows[ok]] = np.asarray(cond, dtype=bool)
        return out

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
        for i in range(len(p)):
            if self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
        calm = self._calm_mask(rows)
        p = np.where(calm, np.maximum(p, self.BULL_P), p)
        if self.CRASH_COL in rows:
            crash = rows[self.CRASH_COL].astype(float).values
            skip = (syms == self.SPY) & (p >= self.UP_THR) & (crash > self.CRASH_X)
            p = np.where(skip, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
