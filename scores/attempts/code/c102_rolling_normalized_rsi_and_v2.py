"""RSI and momentum-ratio features with confidence-sized debit spreads and a more regularised model."""
import numpy as np
import pandas as pd

from agent.model import FEATURES, PRICE_COLUMNS, Forecast
from lightgbm import LGBMClassifier


class Challenger:
    name = "rsi_mom_conf"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.05,
        "target_dte": 21,
        "min_dte": 10,
        "max_dte": 40,
        "hold_days": 5,
        "profit_take_pct": None,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.60,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": True,
        "max_open_positions": 5,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=400, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_lambda=10.0, random_state=7, n_jobs=1, verbose=-1, deterministic=True,
        )
        self._mom = None
        self.fitted = False

    @staticmethod
    def _mom_long(df):
        # causal: pct_change(k) at date t uses only closes at or before t
        d = df[["date", "symbol", "close"]].sort_values(["symbol", "date"])
        g = d.groupby("symbol")["close"]
        mom = g.pct_change(5) - g.pct_change(20)
        return pd.DataFrame({
            "date": d["date"].values,
            "symbol": d["symbol"].values,
            "mom_ratio": mom.values,
        })

    def _cols(self):
        return list(FEATURES) + ["mom_ratio"]

    def _design(self, rows):
        r = rows[["date", "symbol"]].merge(self._mom, on=["date", "symbol"], how="left")
        X = pd.DataFrame({c: rows[c].values for c in FEATURES})
        X["mom_ratio"] = r["mom_ratio"].values
        return X[self._cols()]

    def fit(self, data, as_of=None):
        self._mom = self._mom_long(data)
        full = data.merge(self._mom, on=["date", "symbol"], how="left")
        train = full.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[self._cols()], train["y"].astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows):
        X = self._design(rows)
        return self.clf.predict_proba(X)[:, 1]

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
