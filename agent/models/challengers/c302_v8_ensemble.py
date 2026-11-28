"""v8 with an average of three forecasters: LightGBM (v8's own), the MLP and the TFT. Models that make
different kinds of mistakes partly cancel out when averaged, so the average is rarely worse than its best
member. Same trading rules and volatility stand-aside filter as v8.

No look-ahead: each member is trained only on rows whose outcome was known by the training date
(label_date <= as_of), and scaling uses training rows only. The TFT is slow to train, so it is retrained
every third time the others are (about every 3 months)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES
from agent.models.challengers.c208_slightly_otm_calls_for_hig import Challenger as V8
from agent.models.challengers.c300_v8_mlp import make_mlp


class Challenger(V8):
    name = "v8_ensemble"
    version = "v1"
    USE_TFT = True
    TFT_EVERY = 3            # retrain the TFT on every 3rd fit
    TFT_SECONDS = 120.0

    def __init__(self):
        super().__init__()
        self.mlp = make_mlp()
        self.tft, self.fits = None, 0

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        super().fit(data, as_of)                     # LightGBM + the volatility filter
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        self.mlp.fit(train[FEATURES], train["y"].astype(int))
        if self.USE_TFT:
            from agent.models.tft import TFTModel
            if self.tft is None or self.fits % self.TFT_EVERY == 0:
                try:
                    self.tft = TFTModel(max_train_seconds=self.TFT_SECONDS).fit(data, as_of)
                except Exception:
                    self.tft = None
            elif self.tft is not None:
                self.tft.attach(data)
        self.fits += 1
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        parts = [self.clf.predict_proba(rows[FEATURES])[:, 1], self.mlp.predict_proba(rows[FEATURES])[:, 1]]
        if self.tft is not None:
            try:
                parts.append(self.tft.predict_proba(rows))
            except Exception:
                pass
        p = np.mean(np.vstack(parts), axis=0).astype(float)
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        for i in range(len(p)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
        return p
