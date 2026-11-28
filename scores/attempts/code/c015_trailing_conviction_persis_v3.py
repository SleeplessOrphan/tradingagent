"""Persistence-smoothed LightGBM (strong smoothing): equal weight on today's and the prior trading day's probability."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "persist_strong"
    version = "v1"
    retrain_every = 21
    ALPHA = 0.5          # weight on today's probability; (1 - ALPHA) on the prior trading day's
    SEED = 7
    TOL_DAYS = 4         # max calendar gap to count as the prior trading day

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=-1, verbose=-1,
        )
        self.fitted = False
        self._hist = None

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))

        # history of features (used only for strictly earlier dates at prediction time)
        hist = data[["date", "symbol"] + FEATURES].copy()
        hist["date"] = pd.to_datetime(hist["date"])
        hist["_mark"] = 1.0
        self._hist = hist.sort_values("date", kind="stable").reset_index(drop=True)
        self.fitted = True
        return self

    def _prior_proba(self, rows: pd.DataFrame, n: int) -> np.ndarray:
        prev_p = np.full(n, 0.5)
        if self._hist is None or n == 0:
            return prev_p
        left = pd.DataFrame({
            "date": pd.to_datetime(rows["date"].values),
            "symbol": rows["symbol"].values,
            "_i": np.arange(n),
        }).sort_values("date", kind="stable")
        m = pd.merge_asof(
            left, self._hist, on="date", by="symbol", direction="backward",
            allow_exact_matches=False, tolerance=pd.Timedelta(days=self.TOL_DAYS),
        )
        ok = m["_mark"].notna().values
        if ok.any():
            pp = self.clf.predict_proba(m.loc[ok, FEATURES])[:, 1]
            prev_p[m["_i"].values[ok]] = pp
        return prev_p

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        rows = rows.reset_index(drop=True)
        n = len(rows)
        p = self.clf.predict_proba(rows[FEATURES])[:, 1]
        prev_p = self._prior_proba(rows, n)
        out = self.ALPHA * p + (1.0 - self.ALPHA) * prev_p
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
