"""Champion LightGBM with an overextended-run stand-aside filter (stronger: streak >= 3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast

P_LONG = 0.58
P_SHORT = 0.42
NEUTRAL = 0.50


class Challenger:
    name = "run_filter_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.streak_min = 3
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
        )
        self.fitted = False
        self._streaks = {}

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        # streak at (symbol, date) depends only on returns up to that date
        self._streaks = self._build_streaks(data)
        self.fitted = True
        return self

    @staticmethod
    def _build_streaks(data: pd.DataFrame) -> dict:
        df = data[["symbol", "date", "ret_1"]].sort_values(["symbol", "date"])
        out = {}
        for sym, g in df.groupby("symbol", sort=False):
            r = g["ret_1"].to_numpy(dtype=float)
            dates = g["date"].to_numpy()
            up = 0
            dn = 0
            for i in range(len(r)):
                x = r[i]
                if x > 0:
                    up += 1
                    dn = 0
                elif x < 0:
                    dn += 1
                    up = 0
                else:
                    up = 0
                    dn = 0
                out[(sym, pd.Timestamp(dates[i]))] = (up, dn)
        return out

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float).copy()
        for i, (s, d) in enumerate(zip(rows["symbol"], rows["date"])):
            u, dn = self._streaks.get((s, pd.Timestamp(d)), (0, 0))
            if p[i] >= P_LONG and u >= self.streak_min:
                p[i] = NEUTRAL
            elif p[i] <= P_SHORT and dn >= self.streak_min:
                p[i] = NEUTRAL
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
