"""Challenger mid: cross-sectional 5-day relative return plus a moderate high-volatility shrink toward 0.5."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "xs_rel5_mid"
    version = "v1"
    retrain_every = 21

    # rows in the top 20% of trailing vol (vs training distribution) have their edge halved
    VOL_CUT = 0.80
    SHRINK = 0.5

    def __init__(self):
        self.feats = list(FEATURES) + ["rel_ret_5"]
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
        )
        self.vol_ref = np.array([], dtype=float)
        self.fitted = False

    @staticmethod
    def _add_rel(df: pd.DataFrame) -> pd.DataFrame:
        # same-date cross-sectional median of 5d return; uses only that date's rows
        out = df.copy()
        med = out.groupby("date")["ret_5"].transform("median")
        out["rel_ret_5"] = out["ret_5"] - med
        return out

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        full = self._add_rel(data)
        train = full.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.vol_ref = np.sort(train["vol_20"].dropna().to_numpy(dtype=float))
        self.clf.fit(train[self.feats], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        r = self._add_rel(rows)
        p = self.clf.predict_proba(r[self.feats])[:, 1].astype(float)
        if self.SHRINK > 0.0 and len(self.vol_ref) > 0:
            v = rows["vol_20"].to_numpy(dtype=float)
            pct = np.searchsorted(self.vol_ref, v, side="right") / float(len(self.vol_ref))
            pct = np.where(np.isnan(v), 0.0, pct)
            mask = pct > self.VOL_CUT
            p = np.where(mask, 0.5 + (p - 0.5) * (1.0 - self.SHRINK), p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
