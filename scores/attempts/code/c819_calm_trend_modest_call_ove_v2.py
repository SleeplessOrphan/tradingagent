from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'direction': 'long_only', 'up_threshold': 0.505,
                'down_threshold': 0.42, 'hold_days': 15, 'stop_loss_pct': 0.5,
                'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.01,
                'risk_per_trade_pct': 0.0075, 'max_open_positions': 6, 'max_premium_pct': 0.05}
    name = "calm_call_mid"
    version = "v1"
    retrain_every = 21

    TECH = ("AAPL", "MSFT", "NVDA")
    OVERLAY = ("SPY", "QQQ")
    NEUTRAL = 0.46
    OVERLAY_P = 0.9
    TECH_HURDLE = 0.512
    VIX_CALM = 18.0
    REQUIRE_RET20 = False

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False

    @staticmethod
    def _X(df):
        return df[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(self._X(train), train["y"].astype(int))
        self.fitted = True
        return self

    def _calm(self, gap50, ret20, vix) -> bool:
        if not (np.isfinite(gap50) and np.isfinite(vix)):
            return False
        if gap50 <= 0.0 or vix >= self.VIX_CALM:
            return False
        if self.REQUIRE_RET20 and not (np.isfinite(ret20) and ret20 > 0.0):
            return False
        return True

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p_model = self.clf.predict_proba(self._X(rows))[:, 1].astype(float)
        n = len(p_model)
        syms = rows["symbol"].astype(str).values
        gap50 = rows["gap_sma50"].astype(float).values
        ret20 = rows["ret_20"].astype(float).values
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        out = np.full(n, self.NEUTRAL, dtype=float)
        for i in range(n):
            sym = syms[i]
            if sym in self.TECH and p_model[i] >= self.TECH_HURDLE:
                out[i] = p_model[i]
            elif sym in self.OVERLAY and self._calm(gap50[i], ret20[i], vix[i]):
                out[i] = self.OVERLAY_P
        return np.clip(out, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
