"""Trend-and-regime model (registry key "trend"): a different kind of forecaster from the tree models.

Markets behave differently when calm and when stressed, so it fits two small logistic regressions on
trend and market-wide inputs: one for calm days and one for stressed days (VIX above its training
median, or 20-day volatility when VIX is not available). Few inputs, heavy regularisation, so it
cannot memorise noise. Missing values (e.g. no VIX in the cache) are filled with training medians.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..market import MARKET_FEATURES
from ..model import Forecast

TREND_FEATURES = ["ret_5", "ret_20", "gap_sma50", "sma10_vs_50", "vol_ratio"]
CONTEXT = ["mk_breadth", "mk_rel_strength", "mk_vix", "mk_vix_term", "mk_rv_iv"]


class TrendRegimeModel:
    key = "trend"
    name = "trend_regime"
    version = "v1"
    retrain_every = 21

    def __init__(self, C: float = 0.2):
        self.C = C
        self.features = TREND_FEATURES + [c for c in CONTEXT if c in MARKET_FEATURES]
        self.models: dict[str, object] = {}
        self.cut = None
        self.fitted = False

    def _pipe(self):
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                             LogisticRegression(C=self.C, max_iter=2000))

    def _stress(self, rows: pd.DataFrame) -> np.ndarray:
        v = rows[self.cut_col].astype(float).values
        return np.where(np.isnan(v), False, v > self.cut)

    def fit(self, data: pd.DataFrame, as_of=None) -> "TrendRegimeModel":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 200:
            raise ValueError("not enough training data")
        for c in self.features:
            if c not in train:
                train = train.assign(**{c: np.nan})
        self.cut_col = "mk_vix" if "mk_vix" in train and train["mk_vix"].notna().mean() > 0.5 else "vol_20"
        self.cut = float(np.nanmedian(train[self.cut_col].astype(float)))
        stress = self._stress(train)
        y = train["y"].astype(int).values
        X = train[self.features].astype(float).values
        self.models = {"all": self._pipe().fit(X, y)}
        for name, mask in (("calm", ~stress), ("stress", stress)):
            if mask.sum() >= 200 and len(np.unique(y[mask])) == 2:
                self.models[name] = self._pipe().fit(X[mask], y[mask])
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        rows = rows.copy()
        for c in self.features:
            if c not in rows:
                rows[c] = np.nan
        X = rows[self.features].astype(float).values
        p = self.models["all"].predict_proba(X)[:, 1]
        stress = self._stress(rows)
        for name, mask in (("calm", ~stress), ("stress", stress)):
            if name in self.models and mask.any():
                p[mask] = self.models[name].predict_proba(X[mask])[:, 1]
        return p.astype(float)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
