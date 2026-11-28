import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    name = "volreg_strong"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.54,
        "down_threshold": 0.46,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.035,
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 40,
        "hold_days": 9,
        "profit_take_pct": 0.65,
        "stop_loss_pct": 0.50,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 5,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    VOL_WINDOW = 20
    VOL_MIN_OBS = 15
    PCTL_MIN_OBS = 60
    VOL_PCTL = 0.67
    # base deviation (0.54 -> 0.04) divided by high-vol deviation (0.62 -> 0.12)
    HIGH_VOL_SHRINK = 0.04 / 0.12

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=4, verbose=-1,
        )
        self.fitted = False
        self._flag = None

    def _regime_flags(self, data):
        d = data[["date", "symbol", "close"]].copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values(["symbol", "date"])
        d["lr"] = np.log(d["close"].astype(float))
        d["lr"] = d.groupby("symbol")["lr"].diff()
        d["vol"] = d.groupby("symbol")["lr"].transform(
            lambda s: s.rolling(self.VOL_WINDOW, min_periods=self.VOL_MIN_OBS).std()
        )
        d["q"] = d.groupby("symbol")["vol"].transform(
            lambda s: s.expanding(min_periods=self.PCTL_MIN_OBS).quantile(self.VOL_PCTL)
        )
        d["high"] = (d["vol"] > d["q"]).fillna(False).astype(bool)
        idx = pd.MultiIndex.from_arrays([d["date"].values, d["symbol"].values])
        flags = pd.Series(d["high"].values, index=idx)
        flags = flags[~flags.index.duplicated()]
        return flags

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self._flag = self._regime_flags(data)
        self.fitted = True
        return self

    def _lookup(self, rows):
        n = len(rows)
        if self._flag is None:
            return np.zeros(n, dtype=bool)
        idx = pd.MultiIndex.from_arrays(
            [pd.to_datetime(rows["date"]).values, rows["symbol"].values]
        )
        vals = self._flag.reindex(idx).values
        return pd.Series(vals).fillna(False).astype(bool).values

    def predict_proba(self, rows):
        p = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        flags = self._lookup(rows)
        p_adj = np.where(flags, 0.5 + (p - 0.5) * self.HIGH_VOL_SHRINK, p)
        return np.clip(p_adj, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
