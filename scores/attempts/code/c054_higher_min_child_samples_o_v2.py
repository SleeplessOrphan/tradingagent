"""Challenger v2: stronger regularisation (min_child_samples=100, reg_lambda=5, depth 3, 60 trees)
with a tighter trailing volatility-percentile stand-aside filter (vol above 70th pct -> p_up = 0.50)."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "lgbm_mcs100_vol70"
    version = "v1"
    retrain_every = 21

    VOL_PCT = 70.0
    WINDOW = 252
    MIN_HIST = 40
    MIN_CHILD = 100
    REG_LAMBDA = 5.0
    DEPTH = 3
    N_EST = 60
    SEED = 7

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=self.N_EST, learning_rate=0.03, num_leaves=15, max_depth=self.DEPTH,
            min_child_samples=self.MIN_CHILD, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=self.REG_LAMBDA, random_state=self.SEED, n_jobs=1, verbose=-1,
        )
        self._hist = {}
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))

        # trailing vol history per symbol (filtered by row date at predict time, so no lookahead)
        hist = data[["date", "symbol", "vol_20"]].dropna(subset=["vol_20"])
        self._hist = {}
        for sym, g in hist.groupby("symbol", sort=False):
            g = g.sort_values("date")
            self._hist[sym] = (
                pd.to_datetime(g["date"]).values,
                g["vol_20"].to_numpy(dtype=float),
            )
        self.fitted = True
        return self

    def _vol_filter(self, rows: pd.DataFrame) -> np.ndarray:
        """True where the row is too volatile versus its own trailing history."""
        flags = np.zeros(len(rows), dtype=bool)
        syms = rows["symbol"].to_numpy()
        dates = pd.to_datetime(rows["date"]).values
        vols = rows["vol_20"].to_numpy(dtype=float)
        for i in range(len(rows)):
            entry = self._hist.get(syms[i])
            if entry is None or np.isnan(vols[i]):
                continue
            hd, hv = entry
            idx = np.searchsorted(hd, dates[i], side="right")  # only dates <= row date
            window = hv[max(0, idx - self.WINDOW):idx]
            if len(window) < self.MIN_HIST:
                continue
            pct = 100.0 * np.mean(window <= vols[i])
            if pct > self.VOL_PCT:
                flags[i] = True
        return flags

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        if len(self._hist) > 0 and "vol_20" in rows.columns:
            flags = self._vol_filter(rows)
            p = np.where(flags, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
