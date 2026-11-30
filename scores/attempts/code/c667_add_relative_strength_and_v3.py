"""Variant C: v9 champion + three added features (rel_strength_20d, rv_ratio_5_20, and rel_strength_5d),
colsample 0.7, otherwise the same model and strategy."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.023}
    name = "relstr_rvratio_c"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0
    NEW = ["rel_strength_20d", "rv_ratio_5_20", "rel_strength_5d"]

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.feat = None

    def _new_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(["date", "symbol"]).copy()
        df["date"] = pd.to_datetime(df["date"])
        spy_rows = df.loc[df["symbol"] == "SPY"].drop_duplicates("date").set_index("date")

        def rel_of(col):
            x = df[col].astype(float)
            bench = df["date"].map(spy_rows[col].astype(float))
            med = x.groupby(df["date"]).transform("median")
            return x - bench.fillna(med)

        r1 = df["ret_1"].astype(float)
        s5 = r1.groupby(df["symbol"]).transform(lambda s: s.rolling(5, min_periods=5).std())
        s20 = r1.groupby(df["symbol"]).transform(lambda s: s.rolling(20, min_periods=20).std())
        ratio = (s5 / s20.replace(0, np.nan)).clip(0.2, 5.0)
        out = pd.DataFrame({
            "rel_strength_20d": rel_of("ret_20").values,
            "rv_ratio_5_20": ratio.values,
            "rel_strength_5d": rel_of("ret_5").values,
        }, index=pd.MultiIndex.from_arrays([df["date"].values, df["symbol"].values]))
        return out[~out.index.duplicated(keep="last")]

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        self.feat = self._new_features(data)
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

    def _design(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[FEATURES].copy()
        key = pd.MultiIndex.from_arrays([pd.to_datetime(rows["date"]).values, rows["symbol"].values])
        got = self.feat.reindex(key)
        for c in self.NEW:
            X[c] = got[c].values
        return X

    def _build_vol(self, data: pd.DataFrame) -> None:
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = g["ret_1"].astype(float).rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std()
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

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(self._design(rows))[:, 1].astype(float).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
