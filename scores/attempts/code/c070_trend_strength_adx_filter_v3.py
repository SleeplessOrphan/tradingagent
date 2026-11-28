from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast

ADX_PERIOD = 14
ADX_MIN = 25.0  # stronger filter: stand aside unless trend strength is clearly present


class Challenger:
    name = "adx_filter_strong"
    version = "v1"
    retrain_every = 21

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=-1, verbose=-1,
        )
        self.fitted = False
        self._hist = None

    @staticmethod
    def _adx_table(hist: pd.DataFrame, period: int) -> pd.DataFrame:
        # Close-only ADX built from one-day returns (causal: value at a row uses only its past).
        h = hist.sort_values(["symbol", "date"]).reset_index(drop=True)
        r = h["ret_1"].fillna(0.0).astype(float)
        h["_up"] = r.clip(lower=0.0)
        h["_dn"] = (-r).clip(lower=0.0)
        h["_tr"] = r.abs()
        alpha = 1.0 / period
        ew = h.groupby("symbol", sort=False)[["_up", "_dn", "_tr"]].ewm(alpha=alpha, adjust=False).mean()
        ew = ew.reset_index(level=0, drop=True).sort_index()
        tr = ew["_tr"].replace(0.0, np.nan)
        pdi = 100.0 * ew["_up"] / tr
        mdi = 100.0 * ew["_dn"] / tr
        denom = (pdi + mdi).replace(0.0, np.nan)
        h["_dx"] = (100.0 * (pdi - mdi).abs() / denom).fillna(0.0).to_numpy()
        adx = h.groupby("symbol", sort=False)["_dx"].ewm(alpha=alpha, adjust=False).mean()
        adx = adx.reset_index(level=0, drop=True).sort_index()
        out = pd.DataFrame({"date": h["date"].to_numpy(), "symbol": h["symbol"].to_numpy(),
                            "adx": adx.to_numpy()})
        return out

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self._hist = data[["date", "symbol", "ret_1"]].copy()
        self.fitted = True
        return self

    def _adx_for(self, rows: pd.DataFrame):
        if self._hist is None:
            return None
        dmax = rows["date"].max()
        hist = self._hist[self._hist["date"] <= dmax]
        table = self._adx_table(hist, ADX_PERIOD)
        key = table.drop_duplicates(["date", "symbol"]).set_index(["date", "symbol"])["adx"]
        idx = pd.MultiIndex.from_arrays([rows["date"].to_numpy(), rows["symbol"].to_numpy()],
                                        names=["date", "symbol"])
        return key.reindex(idx).to_numpy(dtype=float)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        adx = self._adx_for(rows)
        if adx is not None:
            flat = np.nan_to_num(adx, nan=np.inf) < ADX_MIN
            p = np.where(flat, 0.5, p)
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
