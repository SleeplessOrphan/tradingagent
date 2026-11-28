import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, Forecast


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))


class Challenger:
    name = "platt_calib_weak"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.55,
        "down_threshold": 0.45,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.05,
        "target_dte": 30,
        "min_dte": 24,
        "max_dte": 38,
        "hold_days": 10,
        "profit_take_pct": None,
        "stop_loss_pct": None,
        "max_debit_to_width": 0.75,
        "risk_per_trade_pct": 0.025,
        "size_by_confidence": False,
        "max_open_positions": 6,
        "max_new_trades_per_day": 5,
        "daily_loss_stop_pct": 0.03,
    }

    calib_frac = 0.25  # latest share of training dates used to fit the Platt calibrator
    seed = 7

    def __init__(self):
        self.clf = None
        self.platt = None
        self.fitted = False

    def _base(self):
        return LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=self.seed, n_jobs=1, verbose=-1,
        )

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        train = train.sort_values(["date", "symbol"], kind="mergesort")
        if len(train) < 500 or train["y"].nunique() < 2:
            raise ValueError("not enough training data")

        X = train[FEATURES].to_numpy(dtype=float)
        y = train["y"].to_numpy().astype(int)
        dates = train["date"].to_numpy()
        n = len(train)

        # time-ordered split: earlier dates fit the base model, later dates fit the calibrator
        cut_idx = int(n * (1.0 - self.calib_frac))
        cut_date = dates[min(max(cut_idx, 1), n - 1)]
        fit_mask = dates < cut_date
        cal_mask = ~fit_mask

        self.platt = None
        if (fit_mask.sum() >= 300 and cal_mask.sum() >= 200
                and len(np.unique(y[cal_mask])) == 2):
            base0 = self._base().fit(X[fit_mask], y[fit_mask])
            raw_cal = base0.predict_proba(X[cal_mask])[:, 1]
            z = _logit(raw_cal).reshape(-1, 1)
            self.platt = LogisticRegression(C=1.0, random_state=self.seed).fit(z, y[cal_mask])

        # final base model on all available training rows
        self.clf = self._base().fit(X, y)
        self.fitted = True
        return self

    def predict_proba(self, rows):
        if not self.fitted:
            raise RuntimeError("model not fitted")
        if len(rows) == 0:
            return np.array([], dtype=float)
        X = rows[FEATURES].to_numpy(dtype=float)
        p = self.clf.predict_proba(X)[:, 1]
        if self.platt is not None:
            p = self.platt.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
