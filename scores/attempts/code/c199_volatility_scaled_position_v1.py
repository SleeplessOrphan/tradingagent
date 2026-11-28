"""Challenger: champion (LightGBM + vol stand-aside, single options) with cross-sectional
volatility-scaled sizing (spec band 1.4%-2.4%, reference 2.0%, HV20 vs universe median).

The engine only exposes per-trade size via size_by_confidence, which scales risk by
clip(|p_up-0.5|/0.2, 0.25, 1). So the forecast is re-encoded as
    bullish p = 0.5 + 0.2*vs,   bearish p = 0.5 - 0.2*vs,   vs = trade_risk / RISK_HI,
with direction taken from the model's 0.58 / 0.42 thresholds and risk_per_trade_pct = RISK_HI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from agent.model import FEATURES, Forecast


class Challenger:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35,
                'min_dte': 25, 'max_dte': 50, 'up_threshold': 0.5001, 'down_threshold': 0.4999,
                'size_by_confidence': True, 'risk_per_trade_pct': 0.024}
    name = "volsize_spec"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    MIN_HIST = 50

    MODEL_UP = 0.58
    MODEL_DOWN = 0.42

    HV_REF = 0.02     # reference risk at median HV20
    RISK_LO = 0.014   # sizing floor
    RISK_HI = 0.024   # sizing cap (equals strategy risk_per_trade_pct)
    EXPO = 1.0        # risk = HV_REF * (median/HV) ** EXPO, then clipped

    def __init__(self):
        self.clf = LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )
        self.fitted = False
        self.vol_hist = {}
        self.hv_tbl = None
        self.med_hv = None

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        self.clf.fit(train[FEATURES], train["y"].astype(int))
        self.fitted = True
        self._build_vol(data)
        self._build_hv(data)
        return self

    def _build_vol(self, data: pd.DataFrame) -> None:
        # Realized vol at date d uses only ret_1 up to d (causal rolling std).
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = (
                g["ret_1"].astype(float)
                .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
                .std()
            )
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values)

    def _build_hv(self, data: pd.DataFrame) -> None:
        # Annualised HV20 per (date, symbol), causal; cross-sectional median per date
        # over traded names (SPY excluded), computed from that date's cross-section only.
        d = data[["date", "symbol", "ret_1"]].copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values(["symbol", "date"])
        d["hv"] = (
            d.groupby("symbol")["ret_1"]
            .transform(lambda s: s.astype(float).rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std())
            * np.sqrt(252.0)
        )
        tbl = d.set_index(["date", "symbol"])["hv"]
        self.hv_tbl = tbl[~tbl.index.duplicated()]
        uni = d[d["symbol"] != "SPY"]
        self.med_hv = uni.groupby("date")["hv"].median()

    def _stand_aside(self, sym, date) -> bool:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v = hist
        # only use vol observations strictly before the row's date (i.e. up to t-1)
        idx = int(np.searchsorted(d, date, side="left"))
        if idx < self.MIN_HIST:
            return False
        cur = v[idx - 1]
        window = v[max(0, idx - self.PCT_WINDOW):idx]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < self.MIN_HIST:
            return False
        thr = float(np.quantile(window, self.PCT_Q))
        return bool(cur > thr)

    def _vs(self, hv, med) -> float:
        if not (np.isfinite(hv) and np.isfinite(med) and hv > 1e-6 and med > 0):
            risk = self.HV_REF
        else:
            risk = self.HV_REF * (med / hv) ** self.EXPO
        risk = min(max(risk, self.RISK_LO), self.RISK_HI)
        return risk / self.RISK_HI

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        base = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        dates = pd.DatetimeIndex(pd.to_datetime(rows["date"]))
        dates_np = dates.values
        syms = rows["symbol"].values
        hv = self.hv_tbl.reindex(pd.MultiIndex.from_arrays([dates, syms])).values.astype(float)
        med = self.med_hv.reindex(dates).values.astype(float)
        out = np.full(len(base), 0.5)
        for i in range(len(base)):
            if syms[i] == "SPY" or self._stand_aside(syms[i], dates_np[i]):
                continue
            if base[i] >= self.MODEL_UP:
                sgn = 1.0
            elif base[i] <= self.MODEL_DOWN:
                sgn = -1.0
            else:
                continue
            vs = self._vs(hv[i], med[i])
            out[i] = 0.5 + sgn * 0.2 * vs
        return out

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
