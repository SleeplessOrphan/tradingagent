"""Champion-style LightGBM forecast with a low-ATR chop stand-aside filter (strong setting)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "atr_chop_strong"
    version = "v1"
    retrain_every = 21

    ATR_WINDOW = 10      # days for the ATR proxy (mean |ret_1|, since OHLC is not in the table)
    PCT_WINDOW = 60      # rolling window for the per-symbol percentile rank
    PCT_CUTOFF = 0.25    # stand aside when ATR/Close percentile is below this (strong filtering)
    SEED = 7

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.SEED, n_jobs=-1, verbose=-1,
        )
        self.fitted = False
        self._pct = None

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        self._build_filter(data)
        return self

    def _build_filter(self, data: pd.DataFrame) -> None:
        # Causal per-symbol series: each value depends only on that symbol's rows up to its own date.
        df = data[["date", "symbol", "ret_1"]].sort_values(["symbol", "date"]).copy()
        df["a"] = df["ret_1"].abs()
        df["atr"] = df.groupby("symbol")["a"].transform(
            lambda s: s.rolling(self.ATR_WINDOW, min_periods=self.ATR_WINDOW).mean()
        )

        def pct_rank(s: pd.Series) -> pd.Series:
            def rank_last(w: np.ndarray) -> float:
                last = w[-1]
                if np.isnan(last):
                    return np.nan
                valid = w[~np.isnan(w)]
                return float(np.mean(valid <= last))
            return s.rolling(self.PCT_WINDOW, min_periods=self.PCT_WINDOW // 2).apply(rank_last, raw=True)

        df["pct"] = df.groupby("symbol")["atr"].transform(pct_rank)
        df = df.drop_duplicates(["symbol", "date"], keep="last")
        self._pct = df.set_index(["symbol", "date"])["pct"]

    def _low_vol_mask(self, rows: pd.DataFrame) -> np.ndarray:
        if self._pct is None:
            raise ValueError("model not fitted")
        idx = pd.MultiIndex.from_arrays([rows["symbol"], rows["date"]])
        pct = self._pct.reindex(idx).to_numpy(dtype=float)
        # NaN (not enough history) -> keep the champion forecast
        return np.where(np.isnan(pct), False, pct < self.PCT_CUTOFF)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = np.asarray(self.clf.predict_proba(rows[FEATURES])[:, 1], dtype=float).copy()
        p[self._low_vol_mask(rows)] = 0.5
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
