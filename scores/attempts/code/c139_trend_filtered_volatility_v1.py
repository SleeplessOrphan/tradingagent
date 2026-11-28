"""Trend-filtered volatility consensus ensemble, variant A (spec-faithful, weakest filter)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import Forecast

_LR_FEATS = ["mom10", "mom20", "dist50_atr"]


class Challenger:
    name = "trend_vol_consensus_a"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.03,
        "target_dte": 32,
        "min_dte": 25,
        "max_dte": 38,
        "hold_days": 8,
        "profit_take_pct": 0.60,
        "stop_loss_pct": 0.50,
        "max_debit_to_width": 0.75,
        "min_credit_to_width": 0.2,
        "risk_per_trade_pct": 0.02,
        "size_by_confidence": False,
        "max_open_positions": 6,
        "max_new_trades_per_day": 2,
        "daily_loss_stop_pct": 0.03,
    }

    # model settings
    C_LR = 0.1          # L2-regularised logistic regression strength (inverse)
    W_CHAMP = 0.5       # equal-weight consensus
    VOL_WINDOW = 252    # trailing window for volatility percentile
    SHRINK = 50.0       # shrinkage of volatility-regime table toward base rate
    MIN_ROWS = 500

    def __init__(self):
        self._feat = None
        self._table = None
        self._base = 0.5
        self._lr = None
        self._mu = None
        self._sd = None
        self.fitted = False

    # ---- causal feature engineering (every value uses only data up to its own date) ----
    def _engineer(self, data: pd.DataFrame) -> pd.DataFrame:
        d = data[["date", "symbol", "high", "low", "close", "gap_sma50", "ret_20", "vol_20"]].copy()
        d = d.sort_values(["symbol", "date"], kind="mergesort")
        prev_close = d.groupby("symbol", sort=False)["close"].shift(1)
        tr = pd.concat(
            [d["high"] - d["low"], (d["high"] - prev_close).abs(), (d["low"] - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        d["tr"] = tr
        d["atr20"] = d.groupby("symbol", sort=False)["tr"].transform(
            lambda s: s.rolling(20, min_periods=10).mean()
        )
        d["mom10"] = d["close"] / d.groupby("symbol", sort=False)["close"].shift(10) - 1.0
        atr_pct = d["atr20"] / d["close"]
        d["dist50_atr"] = d["gap_sma50"] / atr_pct.where(atr_pct > 0)
        d["volpct"] = d.groupby("symbol", sort=False)["vol_20"].transform(
            lambda s: s.rolling(self.VOL_WINDOW, min_periods=60).apply(
                lambda x: np.nan if np.isnan(x[-1]) else float(np.mean(x[~np.isnan(x)] <= x[-1])),
                raw=True,
            )
        )
        out = d.set_index(["symbol", "date"])[["mom10", "ret_20", "dist50_atr", "volpct"]]
        out = out.rename(columns={"ret_20": "mom20"})
        return out[~out.index.duplicated()]

    def _components(self, rows: pd.DataFrame):
        n = len(rows)
        if self._feat is None or self._table is None:
            return np.full(n, 0.5), np.full(n, 0.5)
        idx = pd.MultiIndex.from_arrays([rows["symbol"], rows["date"]])
        F = self._feat.reindex(idx)

        # champion proxy: trailing volatility-percentile regime x 20-day momentum sign
        vp = F["volpct"].to_numpy(float)
        r20 = F["mom20"].to_numpy(float)
        bins = np.clip(np.floor(np.nan_to_num(vp, nan=0.0) * 5).astype(int), 0, 4)
        cell = bins * 2 + (np.nan_to_num(r20, nan=0.0) > 0).astype(int)
        p_champ = np.where(np.isnan(vp) | np.isnan(r20), self._base, self._table[cell])

        # trend-filtered logistic regression
        if self._lr is not None:
            X = F[_LR_FEATS].to_numpy(float)
            bad = np.isnan(X).any(axis=1)
            Xs = np.clip((np.nan_to_num(X) - self._mu) / self._sd, -5, 5)
            p_lr = self._lr.predict_proba(Xs)[:, 1]
            p_lr = np.where(bad, self._base, p_lr)
        else:
            p_lr = np.full(n, self._base)
        return np.asarray(p_champ, float), np.asarray(p_lr, float)

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        self._feat = self._engineer(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if len(train) < self.MIN_ROWS or train["y"].nunique() < 2:
            raise ValueError("not enough training data")

        y = train["y"].astype(int).to_numpy()
        self._base = float(y.mean())
        tr = self._feat.reindex(pd.MultiIndex.from_arrays([train["symbol"], train["date"]]))

        # regime table
        vp = tr["volpct"].to_numpy(float)
        r20 = tr["mom20"].to_numpy(float)
        ok = ~np.isnan(vp) & ~np.isnan(r20)
        bins = np.clip(np.floor(np.nan_to_num(vp, nan=0.0) * 5).astype(int), 0, 4)
        cell = bins * 2 + (np.nan_to_num(r20, nan=0.0) > 0).astype(int)
        cnt = np.bincount(cell[ok], minlength=10).astype(float)
        sm = np.bincount(cell[ok], weights=y[ok], minlength=10)
        self._table = (sm + self.SHRINK * self._base) / (cnt + self.SHRINK)

        # logistic regression on momentum / ATR-normalised trend distance
        X = tr[_LR_FEATS].to_numpy(float)
        okx = ~np.isnan(X).any(axis=1)
        self._lr = None
        if okx.sum() >= self.MIN_ROWS and len(np.unique(y[okx])) == 2:
            Xo = X[okx]
            self._mu = Xo.mean(axis=0)
            self._sd = Xo.std(axis=0) + 1e-12
            clf = LogisticRegression(C=self.C_LR, max_iter=1000, random_state=7)
            clf.fit(np.clip((Xo - self._mu) / self._sd, -5, 5), y[okx])
            self._lr = clf

        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p_champ, p_lr = self._components(rows)
        p = self.W_CHAMP * p_champ + (1.0 - self.W_CHAMP) * p_lr
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
