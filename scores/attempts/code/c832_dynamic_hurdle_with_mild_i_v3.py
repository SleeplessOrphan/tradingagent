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
    name = "iv_prem_damp_3_deep"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

    TECH = ("AAPL", "MSFT", "NVDA")
    BASE_UP = 0.50         # tech threshold in calm vol
    HURDLE_UP = 0.505      # tech threshold when 20d RV is above its 75th percentile
    CHAMP_UP = 0.58        # effective threshold for all other symbols
    DOWN_T = 0.42          # bearish side is left untouched
    NEUTRAL = 0.46         # probability value that produces no trade

    # IV-RV dampener: IV proxy (VIX) minus 20d realised vol (pct points); deeper cut in high-premium regimes
    IV_PREM_T = 3.0
    RISK_BASE = 0.0218
    RISK_DAMP = 0.010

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
        return self

    def _build_vol(self, data: pd.DataFrame) -> None:
        # causal: each entry is a rolling std over past returns only
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = (
                g["ret_1"].astype(float)
                .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
                .std()
            )
            self.vol_hist[str(sym)] = (pd.to_datetime(g["date"]).values, vol.values.astype(float))

    def _vol_state(self, sym, date):
        """Returns (annualised 20d RV in pct points, flag: RV above its trailing 75th percentile)."""
        hist = self.vol_hist.get(sym)
        if hist is None:
            return np.nan, False
        d, v = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < 0:
            return np.nan, False
        cur = v[idx]
        if np.isnan(cur):
            return np.nan, False
        ann_pct = float(cur * np.sqrt(252.0) * 100.0)
        lo = max(0, idx - self.PCT_WINDOW)
        window = v[lo:idx]
        window = window[~np.isnan(window)]
        if len(window) < self.MIN_HIST:
            return ann_pct, False
        q = float(np.quantile(window, self.PCT_Q))
        return ann_pct, bool(cur > q)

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
            sym = str(syms[i])
            _, hot = self._vol_state(sym, dates[i])
            if sym in self.TECH:
                thr = self.HURDLE_UP if hot else self.BASE_UP
            else:
                thr = self.CHAMP_UP
            if np.isnan(p[i]) or (p[i] > self.DOWN_T and p[i] < thr):
                p[i] = self.NEUTRAL
        return p

    def risk_pct(self, rows: pd.DataFrame) -> np.ndarray:
        """Per-row risk fraction: dampened when implied vol (VIX proxy) exceeds 20d RV by IV_PREM_T points."""
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        n = len(rows)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        out = np.full(n, self.RISK_BASE, dtype=float)
        for i in range(n):
            rv_pct, _ = self._vol_state(str(syms[i]), dates[i])
            if np.isnan(vix[i]) or np.isnan(rv_pct):
                continue
            if vix[i] - rv_pct > self.IV_PREM_T:
                out[i] = self.RISK_DAMP
        return out

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
