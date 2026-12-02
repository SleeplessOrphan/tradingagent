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
    # Variant B (medium): pure calm-uptrend SPY bull-put sleeve, one spread at a time
    strategy = {'structure': 'credit', 'direction': 'long_only', 'up_threshold': 0.55,
                'down_threshold': 0.3, 'hold_days': 20, 'profit_take_pct': 0.5,
                'credit_stop_multiple': 1.0, 'stop_loss_pct': 0.5,
                'target_dte': 35, 'min_dte': 25, 'max_dte': 45,
                'strike_offset_pct': 0.025, 'spread_width_pct': 0.04,
                'min_credit_to_width': 0.1,
                'risk_per_trade_pct': 0.01, 'max_open_positions': 1,
                'max_new_trades_per_day': 1}
    name = "calm_spy_bullput_sleeve"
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
    NEUTRAL = 0.5
    SIGNAL = 0.65

    SLEEVE_ONLY = True
    CALM_VOL = 0.14
    CALM_VIX = 17.0
    SMA_N = 50
    NEED_RET20 = False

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
        self.clf.fit(train[FEATURES], y)
        self.lr.fit(self._X(train), y)
        self.has_recent = False
        self.fitted = True
        self._build_vol(data)
        return self

    def _build_vol(self, data):
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = g["ret_1"].astype(float).rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std()
            close = g["close"].astype(float).values
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values, close)

    def _recovering(self, close, idx):
        j = idx - 1 - self.RET_WINDOW
        if j < 0:
            return False
        c1, c0 = close[idx - 1], close[j]
        if np.isnan(c1) or np.isnan(c0) or c0 <= 0:
            return False
        return bool(c1 / c0 - 1.0 > 0.0)

    def _stand_aside(self, sym, date):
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
        return bool(cur > float(np.quantile(window, q)))

    def _calm_uptrend(self, date, vix_now, ret20):
        if vix_now is None or np.isnan(vix_now) or vix_now >= self.CALM_VIX:
            return False
        hist = self.vol_hist.get(self.SPY)
        if hist is None:
            return False
        d, v, close = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < self.SMA_N:
            return False
        vol = float(v[idx]) * np.sqrt(252.0)
        if np.isnan(vol) or vol >= self.CALM_VOL:
            return False
        win = close[idx - self.SMA_N + 1: idx + 1]
        if np.any(np.isnan(win)) or close[idx] <= float(np.mean(win)):
            return False
        if self.NEED_RET20 and (np.isnan(ret20) or ret20 <= 0):
            return False
        if self._stand_aside(self.SPY, date):
            return False
        return True

    def predict_proba(self, rows):
        n = len(rows)
        p = np.full(n, self.NEUTRAL, dtype=float)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        r20 = rows["ret_20"].astype(float).values
        for i in range(n):
            if str(syms[i]) == self.SPY and self._calm_uptrend(dates[i], vix[i], r20[i]):
                p[i] = self.SIGNAL
        return p

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
