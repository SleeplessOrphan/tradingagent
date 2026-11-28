"""Challenger (deadband_mid): shallow LightGBM with a trailing-vol percentile filter
and a medium confidence deadband / shrinkage toward 0.5."""
import numpy as np

from agent.model import FEATURES, Forecast


class Challenger:
    name = "deadband_mid"
    version = "v1"
    retrain_every = 21

    # filter / calibration settings (medium variant, matches planner spec)
    vol_cutoff = 0.80   # rows above this trailing-vol percentile are neutralised to 0.5
    deadband = 0.08     # |p - 0.5| below this is set to 0.5
    shrink = 0.90       # linear shrinkage toward 0.5 for the rest

    def __init__(self):
        from lightgbm import LGBMClassifier

        self.clf = LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1, deterministic=True,
            force_row_wise=True,
        )
        self.vol_ref = np.array([], dtype=float)
        self.fitted = False

    def fit(self, data, as_of=None):
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        vol = train["vol_20"].to_numpy(dtype=float)
        vol = vol[np.isfinite(vol)]
        self.vol_ref = np.sort(vol)
        self.fitted = True
        return self

    def _adjust(self, p, vol):
        p = np.asarray(p, dtype=float)
        vol = np.asarray(vol, dtype=float)
        n = len(self.vol_ref)
        out = np.empty_like(p)
        for i in range(len(p)):
            v = vol[i]
            if n == 0 or not np.isfinite(v):
                pct = 1.0
            else:
                pct = np.searchsorted(self.vol_ref, v, side="right") / n
            if pct > self.vol_cutoff:
                out[i] = 0.5
            elif abs(p[i] - 0.5) < self.deadband:
                out[i] = 0.5
            else:
                out[i] = 0.5 + self.shrink * (p[i] - 0.5)
        return np.clip(out, 0.0, 1.0)

    def predict_proba(self, rows):
        if not self.fitted:
            raise RuntimeError("model not fitted")
        raw = self.clf.predict_proba(rows[FEATURES])[:, 1]
        return self._adjust(raw, rows["vol_20"].to_numpy(dtype=float))

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
