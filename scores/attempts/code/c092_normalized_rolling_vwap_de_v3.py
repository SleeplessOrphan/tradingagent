import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, PRICE_COLUMNS, Forecast

NEW_FEATURES = ["vwap_dev_20d_atr", "volume_surge_ratio_5_20"]


def _roll(df, col, w, how):
    grp = df.groupby("symbol", sort=False)[col]
    if how == "sum":
        return grp.transform(lambda s: s.rolling(w, min_periods=w).sum())
    return grp.transform(lambda s: s.rolling(w, min_periods=w).mean())


def _feature_table(data):
    # causal features: every value at a row uses only bars up to that row's date
    df = data[["date", "symbol", "high", "low", "close", "volume"]].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    prev = df.groupby("symbol", sort=False)["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1
    ).max(axis=1)
    df["tr"] = tr
    df["atr14"] = _roll(df, "tr", 14, "mean")
    df["pv"] = (df["high"] + df["low"] + df["close"]) / 3.0 * df["volume"]
    df["pv20"] = _roll(df, "pv", 20, "sum")
    df["v20sum"] = _roll(df, "volume", 20, "sum")
    df["v5m"] = _roll(df, "volume", 5, "mean")
    df["v20m"] = _roll(df, "volume", 20, "mean")
    vwap20 = df["pv20"] / df["v20sum"].where(df["v20sum"] > 0)
    atr = df["atr14"].where(df["atr14"] > 0)
    df["vwap_dev_20d_atr"] = (df["close"] - vwap20) / atr
    df["volume_surge_ratio_5_20"] = df["v5m"] / df["v20m"].where(df["v20m"] > 0)
    out = df.set_index(["date", "symbol"])[NEW_FEATURES]
    out = out.replace([np.inf, -np.inf], np.nan)
    return out[~out.index.duplicated(keep="last")]


class Challenger:
    name = "vwap_surge_strict"
    version = "v1"
    retrain_every = 21
    strategy = {
        "up_threshold": 0.62,
        "down_threshold": 0.38,
        "size_by_confidence": True,
        "max_open_positions": 3,
    }

    def __init__(self):
        # champion hyperparameters; the stronger idea is expressed through stricter
        # entry filtering and confidence-scaled sizing rather than a different model
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self._table = None

    def _matrix(self, rows):
        base = rows[FEATURES].to_numpy(dtype=float)
        if self._table is None:
            extra = np.full((len(rows), len(NEW_FEATURES)), np.nan)
        else:
            keys = pd.MultiIndex.from_arrays([rows["date"].values, rows["symbol"].values])
            extra = self._table.reindex(keys).to_numpy(dtype=float)
        return np.hstack([base, extra])

    def fit(self, data, as_of=None):
        self._table = _feature_table(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        X = self._matrix(train)
        self.clf.fit(X, train["y"].astype(int).values)
        self.fitted = True
        return self

    def predict_proba(self, rows):
        return self.clf.predict_proba(self._matrix(rows))[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
