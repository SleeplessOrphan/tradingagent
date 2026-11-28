"""Challenger c066 variant 1: LightGBM forecast with a 3-day exhaustion stand-aside
(no call spread after 3 up days, no put spread after 3 down days) and a trailing
volatility-percentile stand-aside."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES, Forecast

RUN_LEN = 3          # consecutive same-sign daily returns that trigger the stand-aside
VOL_WINDOW = 252     # trailing window for the volatility percentile
VOL_MIN_OBS = 60     # minimum observations before the volatility filter applies
VOL_PCT_CUT = 0.9    # stand aside when vol_20 is at or above this trailing percentile
UP_T = 0.58
DOWN_T = 0.42


class Challenger:
    name = "c066_three_day_exhaustion_stand"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
        )
        self.fitted = False
        self._hist = pd.DataFrame({
            "symbol": pd.Series(dtype=object),
            "dk": pd.Series(dtype="int64"),
            "ret_1": pd.Series(dtype=float),
            "vol_20": pd.Series(dtype=float),
        })

    @staticmethod
    def _keys(df: pd.DataFrame) -> np.ndarray:
        return pd.to_datetime(df["date"]).to_numpy().astype("datetime64[ns]").astype("int64")

    def _remember(self, df: pd.DataFrame) -> None:
        add = pd.DataFrame({
            "symbol": df["symbol"].to_numpy(dtype=object),
            "dk": self._keys(df),
            "ret_1": df["ret_1"].to_numpy(dtype=float),
            "vol_20": df["vol_20"].to_numpy(dtype=float),
        })
        hist = pd.concat([self._hist, add], ignore_index=True)
        hist = hist.drop_duplicates(["symbol", "dk"], keep="last")
        self._hist = hist.sort_values(["symbol", "dk"]).reset_index(drop=True)

    def _groups(self) -> dict:
        groups = {}
        for sym, g in self._hist.groupby("symbol", sort=False):
            groups[sym] = (
                g["dk"].to_numpy(),
                g["ret_1"].to_numpy(dtype=float),
                g["vol_20"].to_numpy(dtype=float),
            )
        return groups

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        # history for causal lookbacks only; every lookup filters to dates <= the row's date
        self._remember(data)
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        rows = rows.reset_index(drop=True)
        self._remember(rows)
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        groups = self._groups()
        keys = self._keys(rows)
        for i, sym in enumerate(rows["symbol"].to_numpy(dtype=object)):
            g = groups.get(sym)
            if g is None:
                continue
            dates, rets, vols = g
            j = int(np.searchsorted(dates, keys[i], side="right")) - 1
            if j < 0 or dates[j] != keys[i]:
                continue
            # 3-day exhaustion stand-aside
            if j >= RUN_LEN - 1:
                window = rets[j - RUN_LEN + 1: j + 1]
                up_run = bool(np.all(window > 0))
                down_run = bool(np.all(window < 0))
                if (p[i] >= UP_T and up_run) or (p[i] <= DOWN_T and down_run):
                    p[i] = 0.5
            # trailing volatility-percentile stand-aside
            cur = vols[j]
            if not np.isnan(cur):
                lo = max(0, j - VOL_WINDOW + 1)
                vw = vols[lo: j + 1]
                vw = vw[~np.isnan(vw)]
                if len(vw) >= VOL_MIN_OBS:
                    pct = float(np.mean(vw <= cur))
                    if pct >= VOL_PCT_CUT:
                        p[i] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
