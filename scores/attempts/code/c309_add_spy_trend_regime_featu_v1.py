from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "spy_regime_base"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20      # realized vol window (trading days)
    PCT_WINDOW = 100     # rolling window for the volatility percentile
    PCT_Q = 0.75         # stand aside when vol is above its 75th percentile
    MIN_HIST = 50        # minimum history needed before the filter can fire
    GATE_BAND = None     # no SPY-trend gate in this variant
    SPY_VOL_STAND_ASIDE = False

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.spy = None

    # ---------- SPY regime table (causal: each date uses SPY closes up to that date) ----------
    def _spy_table(self, data: pd.DataFrame) -> pd.DataFrame:
        s = data.loc[data["symbol"] == "SPY", ["date", "close"]].copy()
        s["date"] = pd.to_datetime(s["date"])
        s = s.drop_duplicates("date").sort_values("date").set_index("date")["close"].astype(float)
        sma50 = s.rolling(50, min_periods=50).mean()
        ratio = s / sma50
        ret = s.pct_change()
        vol = ret.rolling(20, min_periods=20).std() * np.sqrt(252)
        q75 = vol.rolling(250, min_periods=120).quantile(0.75)
        return pd.DataFrame({
            "spy_sma50_ratio": ratio,
            "spy_realized_vol_20d": vol,
            "spy_vol_q75": q75,
        })

    def _design(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[FEATURES].astype(float).copy()
        idx = pd.DatetimeIndex(pd.to_datetime(rows["date"]))
        if self.spy is None:
            X["spy_sma50_ratio"] = np.nan
            X["spy_realized_vol_20d"] = np.nan
        else:
            sub = self.spy.reindex(idx)
            X["spy_sma50_ratio"] = sub["spy_sma50_ratio"].values
            X["spy_realized_vol_20d"] = sub["spy_realized_vol_20d"].values
        return X

    def _spy_regime(self, rows: pd.DataFrame):
        idx = pd.DatetimeIndex(pd.to_datetime(rows["date"]))
        if self.spy is None:
            n = len(rows)
            return np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        sub = self.spy.reindex(idx)
        return (sub["spy_sma50_ratio"].values.astype(float),
                sub["spy_realized_vol_20d"].values.astype(float),
                sub["spy_vol_q75"].values.astype(float))

    # ---------- fitting ----------
    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        self.spy = self._spy_table(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = self._design(train)
        self.clf.fit(X, train["y"].astype(int))
        self.fitted = True
        self._build_vol(data)
        return self

    def _build_vol(self, data: pd.DataFrame) -> None:
        # Realized vol at date d uses only ret_1 up to d (causal rolling std).
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = (
                g["ret_1"].astype(float)
                .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
                .std()
            )
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values)

    def _stand_aside(self, sym, date) -> bool:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v = hist
        idx = int(np.searchsorted(d, date, side="left"))
        if idx < self.MIN_HIST:
            return False
        cur = v[idx - 1]
        window = v[max(0, idx - self.PCT_WINDOW):idx]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < self.MIN_HIST:
            return False
        thr = float(np.quantile(window, self.PCT_Q))
        return bool(cur > thr)

    # ---------- prediction ----------
    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        X = self._design(rows)
        p = self.clf.predict_proba(X)[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        ratio, vol, q75 = self._spy_regime(rows)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
                continue
            if self.SPY_VOL_STAND_ASIDE and not np.isnan(vol[i]) and not np.isnan(q75[i]):
                if vol[i] > q75[i]:
                    p[i] = 0.5
                    continue
            if self.GATE_BAND is not None and not np.isnan(ratio[i]):
                band = self.GATE_BAND
                # no bullish calls while SPY is well below its 50-day average,
                # no bearish puts while SPY is well above it
                if p[i] >= 0.5 and ratio[i] < 1.0 - band:
                    p[i] = 0.5
                elif p[i] < 0.5 and ratio[i] > 1.0 + band:
                    p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
