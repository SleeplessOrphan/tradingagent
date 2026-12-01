"""Calm-uptrend SPY credit spreads, variant A (weaker filter, more trades).

The champion strategy is one global dict, so credit spreads cannot apply to SPY alone while the other
symbols keep single options. This variant uses credit spreads globally and gates every non-SPY row to a
neutral 0.5 so they never trade. SPY trades only when VIX < 20 and SPY closes above its 50-day average,
using the model's own probability against up_threshold. Bull put spreads, about 3% OTM, 5-point-equivalent
width, 30-35 DTE, 60% profit take, 1.5x credit stop."""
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
    strategy = {
        'structure': 'credit', 'direction': 'long_only', 'up_threshold': 0.53,
        'strike_offset_pct': 0.03, 'spread_width_pct': 0.01,
        'target_dte': 33, 'min_dte': 30, 'max_dte': 35, 'hold_days': 20,
        'profit_take_pct': 0.6, 'credit_stop_multiple': 1.5, 'min_credit_to_width': 0.1,
        'risk_per_trade_pct': 0.0218, 'max_open_positions': 3, 'max_new_trades_per_day': 1,
    }
    name = "spy_calm_credit_a"
    version = "v1"
    retrain_every = 21

    SPY = "SPY"
    VIX_MAX = 20.0
    SMA_N = 50
    CRASH_COL = "ev_crash_search"

    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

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
        self._build_spy(data)
        return self

    def _build_spy(self, data: pd.DataFrame) -> None:
        g = data[data["symbol"] == self.SPY]
        if len(g) == 0:
            self.spy_dates = np.array([], dtype="datetime64[ns]")
            self.spy_close = np.array([], dtype=float)
            return
        g = g.sort_values("date")
        self.spy_dates = pd.to_datetime(g["date"]).values
        self.spy_close = g["close"].astype(float).values

    def _calm(self, date, vix_now) -> bool:
        if vix_now is None or np.isnan(vix_now) or vix_now >= self.VIX_MAX:
            return False
        idx = int(np.searchsorted(self.spy_dates, date, side="left"))
        if idx >= len(self.spy_dates) or self.spy_dates[idx] != date:
            return False
        if idx + 1 < self.SMA_N:
            return False
        window = self.spy_close[idx + 1 - self.SMA_N: idx + 1]
        c = self.spy_close[idx]
        if np.isnan(window).any() or np.isnan(c):
            return False
        return bool(c > float(window.mean()))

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
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(len(p), np.nan)
        crash = (rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows
                 else np.full(len(p), np.nan))
        for i in range(len(p)):
            if syms[i] != self.SPY:
                p[i] = 0.5
            elif not self._calm(dates[i], vix[i]):
                p[i] = 0.5
            elif p[i] >= 0.53 and not np.isnan(crash[i]) and crash[i] > 0.5:
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
