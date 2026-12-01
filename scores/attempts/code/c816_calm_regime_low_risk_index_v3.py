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
    # Single-call champion settings; the calm-regime index overlay uses the same global settings
    # because the strategy dict is global (per-symbol risk/DTE/hold cannot differ in this interface).
    strategy = {'structure': 'single', 'up_threshold': 0.5, 'hold_days': 15, 'stop_loss_pct': 0.5,
                'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02,
                'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "calm_idx_overlay_c"
    version = "v1"
    retrain_every = 21

    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1
    SPY = "SPY"
    SMA_WINDOW = 50
    CHAMP_UP = 0.58        # filter threshold for ordinary symbols
    NEUTRAL = 0.46         # probability value that produces no trade
    OVERLAY_P = 0.62       # bullish signal fired by the calm-regime index overlay (stronger)
    OVERLAY_SYMS = ("SPY", "QQQ")
    VIX_MAX = 15.0         # strict calm filter (variant c)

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
        self.spy_dates = np.array([], dtype="datetime64[ns]")
        self.spy_close = np.array([], dtype=float)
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

        self._build_spy(data)
        self.fitted = True
        return self

    def _build_spy(self, data: pd.DataFrame) -> None:
        # Causal SPY history: a lookup at date d only uses closes dated <= d.
        g = data[data["symbol"] == self.SPY][["date", "close"]].copy()
        if len(g) == 0:
            self.spy_dates = np.array([], dtype="datetime64[ns]")
            self.spy_close = np.array([], dtype=float)
            self.spy_sma = np.array([], dtype=float)
            return
        g["date"] = pd.to_datetime(g["date"])
        g = g.drop_duplicates("date").sort_values("date")
        c = g["close"].astype(float)
        sma = c.rolling(self.SMA_WINDOW, min_periods=self.SMA_WINDOW).mean()
        self.spy_dates = g["date"].values
        self.spy_close = c.values.astype(float)
        self.spy_sma = sma.values.astype(float)

    def _calm(self, date, vix_now) -> bool:
        # Calm regime: low VIX and SPY above its 50-day average (as of this date).
        if vix_now is None or np.isnan(vix_now) or vix_now >= self.VIX_MAX:
            return False
        if len(self.spy_dates) == 0:
            return False
        k = int(np.searchsorted(self.spy_dates, date, side="right")) - 1
        if k < 0:
            return False
        c, sma = self.spy_close[k], self.spy_sma[k]
        if np.isnan(c) or np.isnan(sma):
            return False
        return bool(c > sma)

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
        p = self._raw_proba(rows)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].astype(str).values
        n = len(p)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        out = np.empty(n, dtype=float)
        for i in range(n):
            pi = float(p[i])
            if syms[i] in self.OVERLAY_SYMS and self._calm(dates[i], vix[i]):
                out[i] = max(pi, self.OVERLAY_P)
            else:
                out[i] = pi if pi >= self.CHAMP_UP else self.NEUTRAL
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
