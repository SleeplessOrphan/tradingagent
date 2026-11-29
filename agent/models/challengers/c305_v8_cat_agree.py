"""v8 that only trades when LightGBM AND CatBoost are both confident (the lower of the two chances of a rise)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from agent.model import FEATURES
from agent.models.challengers.c208_slightly_otm_calls_for_hig import Challenger as V8


class Challenger(V8):
    name = "v8_cat_agree"
    version = "v1"

    def __init__(self):
        super().__init__()
        self.cat = CatBoostClassifier(iterations=200, depth=4, learning_rate=0.05, l2_leaf_reg=5,
                                      random_seed=7, thread_count=1, verbose=0, allow_writing_files=False)

    def fit(self, data, as_of=None):
        super().fit(data, as_of)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        self.cat.fit(train[FEATURES], train["y"].astype(int))
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        base = super().predict_proba(rows)                   # LightGBM with the stand-aside filter
        cat = self.cat.predict_proba(rows[FEATURES])[:, 1].astype(float)
        return np.where(base == 0.5, 0.5, np.where(base >= 0.5, np.minimum(base, cat), np.maximum(base, cat)))
