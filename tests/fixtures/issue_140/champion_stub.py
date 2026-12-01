"""Stand-in champion for tests: always 70% up, never needs training."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.model import Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "stub_champion"
    version = "v1"
    retrain_every = 21

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return np.full(len(rows), 0.7)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
