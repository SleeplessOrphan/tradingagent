"""v8 that only trades when LightGBM AND the three-model average (LightGBM, MLP, TFT) are both confident:
the chance of a rise used is the lower of the two. The average alone traded too often (142 trades vs 92 over
3 years) and dipped too far; requiring agreement keeps v8's selectivity and uses the average as a second opinion."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import FEATURES
from agent.models.challengers.c302_v8_ensemble import Challenger as Ensemble


class Challenger(Ensemble):
    name = "v8_agree"
    version = "v1"

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        ens = super().predict_proba(rows)                    # average, with the stand-aside filter applied
        lgb = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        p = np.where(ens == 0.5, 0.5, np.where(lgb >= 0.5, np.minimum(lgb, ens), np.maximum(lgb, ens)))
        return p
