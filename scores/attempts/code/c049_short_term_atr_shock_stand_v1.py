"""LightGBM forecast with an acute ATR-shock stand-aside filter (medium-strong threshold 1.15)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast


class Challenger:
    name = "atr_shock_s115"
    version = "v1"
    retrain_every = 21

    SHOCK_THRESHOLD = 1.15   # stronger filter: stand aside when 5d/20d abs-range ratio exceeds this
    SHORT_WIN = 5
    LONG_WIN = 20
    SEED = 7

    def __init__(self):
        from lightgbm import LGBMClassifier

        # same deliberately small, heavily regularised model as the champion
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=-1, verbose=-1,
        )
        self.fitted = False
        self._hist = {}

    def _build_history(self, data: pd.DataFrame) -> None:
        # per-symbol absolute daily returns (true-range proxy, since high/low are not in the table);
        # history is filtered by date at prediction time so no future values leak in
        hist = data[["date", "symbol", "ret_1"]].copy()
        hist["date"] = pd.to_datetime(hist["date"])
        hist["a"] = hist["ret_1"].abs().fillna(0.0)
        self._hist = {}
        for sym, g in hist.groupby("symbol", sort=False):
            g = g.sort_values("date")
            self._hist[sym] = (g["date"].values, g["a"].values.astype(float))

    def _shock(self, sym, date) -> bool:
        item = self._hist.get(sym)
        if item is None:
            return False
        dates, a = item
        d = np.datetime64(pd.Timestamp(date))
        idx = int(np.searchsorted(dates, d, side="right"))  # number of history rows dated <= row date
        if idx < self.LONG_WIN:
            return False
        short = a[idx - self.SHORT_WIN:idx].mean()
        long = a[idx - self.LONG_WIN:idx].mean()
        if long <= 1e-12:
            return False
        return bool(short / long > self.SHOCK_THRESHOLD)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        self._build_history(data)
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        out = p.copy()
        for i, (s, d) in enumerate(zip(rows["symbol"], rows["date"])):
            if self._shock(s, d):
                out[i] = 0.5
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
