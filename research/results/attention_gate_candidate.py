"""ChampionBase: v13 champion (92/8 LightGBM/LR blend, 70/30 full/recent LightGBM, trailing-vol stand-aside,
crash-search skip, OTM single options) with SPY re-enabled when the Deflow volatility-premium gate holds.

The idea cannot be implemented exactly. `strategy` is one class-level dict that applies to every symbol, so
SPY cannot use credit spreads while QQQ/AAPL/MSFT/NVDA keep single options. A DTE-dependent profit-take is
also not available. This variant is the strict add-on version. It keeps the champion strategy unchanged for
every symbol and lets SPY trade with the same single options, but only when both of these hold:
  - VIX >= SPY 20-day annualised realised vol (in pct points) + 2.0
  - 252-day VIX IV-rank >= 0.40
SPY uses the model's own probability and the normal thresholds. The crash-search skip still applies to
bullish SPY signals. Nothing changes for the other symbols."""
from __future__ import annotations
from agent.model import Forecast

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class ChampionBase:
    strategy = {'structure': 'single', 'hold_days': 15, 'stop_loss_pct': 0.5, 'target_dte': 35, 'min_dte': 25,
                'max_dte': 50, 'strike_offset_pct': 0.02, 'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "v13_spy_deflow_gate_single"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    PCT_Q_RECOVER = 0.82
    RET_WINDOW = 60
    MIN_HIST = 50
    CRASH_COL = "ev_crash_search"
    CRASH_X = 2.0

    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

    # Deflow SPY gate
    SPY = "SPY"
    VRP_MARGIN = 2.0
    IVR_MIN = 0.40
    IVR_WINDOW = 252
    IVR_MIN_HIST = 60
    SPY_FORCE = None  # no forcing: SPY uses the model's own thresholds

    def __init__(self):
        self.clf = self._make_lgb()
        self.clf_recent = self._make_lgb()
        self.has_recent = False
        self.lr = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=self.LR_C, max_iter=500)),
        ])
        self.fitted = False
        self.vol_hist = {}
        self.vix_dates = np.array([], dtype="datetime64[ns]")
        self.vix_vals = np.array([], dtype=float)

    @staticmethod
    def _make_lgb():
        return LGBMClassifier(
            n_estimators=60, learning_rate=0.04, max_depth=3, num_leaves=7,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=7, n_jobs=1, verbose=-1,
        )

    @staticmethod
    def _X(df):
        return df[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)

    def fit(self, data: pd.DataFrame, as_of=None) -> "ChampionBase":
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 500:
            raise ValueError("not enough training data")
        y = train["y"].astype(int)
        X = self._X(train)
        self.clf.fit(train[FEATURES], y)
        self.lr.fit(X, y)

        dates = np.sort(pd.to_datetime(train["date"]).unique())
        self.has_recent = False
        if len(dates) > self.RECENT_DAYS:
            cutoff = dates[-self.RECENT_DAYS]
            rec = train[pd.to_datetime(train["date"]) >= cutoff]
            if len(rec) >= 500 and rec["y"].nunique() == 2:
                self.clf_recent = self._make_lgb()
                self.clf_recent.fit(rec[FEATURES], rec["y"].astype(int))
                self.has_recent = True
        self.fitted = True
        self._build_vol(data)
        self._build_vix(data)
        return self

    def _build_vol(self, data: pd.DataFrame) -> None:
        self.vol_hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            vol = (
                g["ret_1"].astype(float)
                .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW)
                .std()
            )
            close = g["close"].astype(float).values
            self.vol_hist[sym] = (pd.to_datetime(g["date"]).values, vol.values, close)

    def _build_vix(self, data: pd.DataFrame) -> None:
        if "mk_vix" not in data:
            self.vix_dates = np.array([], dtype="datetime64[ns]")
            self.vix_vals = np.array([], dtype=float)
            return
        v = data[["date", "mk_vix"]].copy()
        v["date"] = pd.to_datetime(v["date"])
        v["mk_vix"] = v["mk_vix"].astype(float)
        v = v.dropna(subset=["mk_vix"])
        s = v.groupby("date")["mk_vix"].first().sort_index()
        self.vix_dates = s.index.values
        self.vix_vals = s.values.astype(float)

    def _recovering(self, close, idx) -> bool:
        j = idx - 1 - self.RET_WINDOW
        if j < 0:
            return False
        c1, c0 = close[idx - 1], close[j]
        if np.isnan(c1) or np.isnan(c0) or c0 <= 0:
            return False
        return bool(c1 / c0 - 1.0 > 0.0)

    def _stand_aside(self, sym, date) -> bool:
        hist = self.vol_hist.get(sym)
        if hist is None:
            return False
        d, v, close = hist
        idx = int(np.searchsorted(d, date, side="left"))
        if idx < self.MIN_HIST:
            return False
        cur = v[idx - 1]
        window = v[max(0, idx - self.PCT_WINDOW):idx]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < self.MIN_HIST:
            return False
        q = self.PCT_Q_RECOVER if self._recovering(close, idx) else self.PCT_Q
        thr = float(np.quantile(window, q))
        return bool(cur > thr)

    def _spy_rv_pct(self, date) -> float:
        hist = self.vol_hist.get(self.SPY)
        if hist is None:
            return np.nan
        d, v, _ = hist
        idx = int(np.searchsorted(d, date, side="right")) - 1
        if idx < 0:
            return np.nan
        return float(v[idx]) * np.sqrt(252.0) * 100.0

    def _iv_rank(self, date, vix_now) -> float:
        k = int(np.searchsorted(self.vix_dates, date, side="left"))
        past = self.vix_vals[max(0, k - (self.IVR_WINDOW - 1)):k]
        if len(past) + 1 < self.IVR_MIN_HIST:
            return np.nan
        allv = np.append(past, vix_now)
        lo, hi = float(np.min(allv)), float(np.max(allv))
        if hi <= lo:
            return np.nan
        return (vix_now - lo) / (hi - lo)

    def _deflow_ok(self, date, vix_now) -> bool:
        if vix_now is None or np.isnan(vix_now):
            return False
        rv = self._spy_rv_pct(date)
        if np.isnan(rv) or vix_now < rv + self.VRP_MARGIN:
            return False
        ivr = self._iv_rank(date, vix_now)
        return bool(not np.isnan(ivr) and ivr >= self.IVR_MIN)

    def _raw_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p_full = self.clf.predict_proba(rows[FEATURES])[:, 1].astype(float)
        if self.has_recent:
            p_rec = self.clf_recent.predict_proba(rows[FEATURES])[:, 1].astype(float)
            p_lgb = (1.0 - self.RECENT_WEIGHT) * p_full + self.RECENT_WEIGHT * p_rec
        else:
            p_lgb = p_full
        p_lr = self.lr.predict_proba(self._X(rows))[:, 1].astype(float)
        return np.clip(self.LGB_WEIGHT * p_lgb + (1.0 - self.LGB_WEIGHT) * p_lr, 0.0, 1.0)

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self._raw_proba(rows).copy()
        dates = pd.to_datetime(rows["date"]).values
        syms = rows["symbol"].values
        crash = rows[self.CRASH_COL].astype(float).values if self.CRASH_COL in rows else np.full(len(p), np.nan)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(len(p), np.nan)
        for i in range(len(p)):
            if syms[i] == self.SPY:
                if not self._deflow_ok(dates[i], vix[i]):
                    p[i] = 0.5
                    continue
                if self.SPY_FORCE is not None:
                    if p[i] >= 0.5:
                        p[i] = max(p[i], 0.5 + self.SPY_FORCE)
                    else:
                        p[i] = min(p[i], 0.5 - self.SPY_FORCE)
                if p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                    p[i] = 0.5
            elif self._stand_aside(syms[i], dates[i]):
                p[i] = 0.5
            elif p[i] > 0.5 and not np.isnan(crash[i]) and crash[i] >= self.CRASH_X:
                p[i] = 0.5
        return p

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]


# Day each 2x page-view spike became public, per stock (written in, as candidates may not read files).
PAGE_VIEW_SPIKE_PUBLIC_DATES = {
 "AAPL": [
  "2015-09-10",
  "2016-04-02",
  "2016-08-31",
  "2016-09-08",
  "2016-09-09",
  "2016-10-11",
  "2016-10-12",
  "2016-10-13",
  "2017-09-13",
  "2017-09-14",
  "2018-08-03",
  "2018-08-04",
  "2018-09-13",
  "2018-09-26",
  "2019-09-11",
  "2019-09-12",
  "2020-02-25",
  "2020-08-15",
  "2020-10-14",
  "2020-10-15",
  "2021-09-15",
  "2021-09-16",
  "2022-09-08",
  "2022-09-09",
  "2022-09-10",
  "2023-06-06",
  "2023-06-07",
  "2023-09-13",
  "2023-09-14",
  "2024-08-16",
  "2024-09-10",
  "2024-09-11",
  "2025-01-10",
  "2025-01-11",
  "2025-01-12",
  "2025-05-17",
  "2025-09-10",
  "2025-09-11",
  "2026-04-02",
  "2026-04-21",
  "2026-04-22",
  "2026-09-01",
  "2026-09-02",
  "2026-09-03",
  "2026-09-10",
  "2026-09-11"
 ],
 "MSFT": [
  "2016-02-13",
  "2016-02-14",
  "2016-06-14",
  "2018-10-16",
  "2018-10-17",
  "2019-08-09",
  "2020-03-15",
  "2020-09-22",
  "2020-09-23",
  "2021-05-04",
  "2021-05-05",
  "2021-05-06",
  "2021-06-18",
  "2021-07-02",
  "2022-01-19",
  "2022-01-20",
  "2022-01-21",
  "2023-02-28",
  "2023-03-18",
  "2023-11-21",
  "2024-07-20",
  "2024-11-13",
  "2025-04-05",
  "2025-08-06",
  "2025-12-16",
  "2025-12-17",
  "2026-10-28",
  "2026-11-14"
 ],
 "NVDA": [
  "2016-05-08",
  "2017-01-06",
  "2017-05-11",
  "2017-05-12",
  "2017-10-24",
  "2017-10-25",
  "2018-01-09",
  "2018-01-10",
  "2018-03-29",
  "2018-08-21",
  "2018-08-22",
  "2018-11-17",
  "2019-01-11",
  "2019-01-29",
  "2019-03-12",
  "2019-09-30",
  "2020-09-02",
  "2020-09-03",
  "2020-09-04",
  "2020-09-14",
  "2020-09-15",
  "2020-09-16",
  "2021-04-13",
  "2021-04-14",
  "2021-11-19",
  "2022-02-09",
  "2022-02-26",
  "2022-09-02",
  "2022-09-18",
  "2022-09-21",
  "2023-02-24",
  "2023-05-25",
  "2023-05-26",
  "2023-05-27",
  "2023-05-28",
  "2023-05-29",
  "2023-05-30",
  "2023-05-31",
  "2023-06-01",
  "2023-06-02",
  "2023-08-24",
  "2023-08-25",
  "2024-02-16",
  "2024-02-22",
  "2024-02-23",
  "2024-02-24",
  "2024-02-25",
  "2024-05-23",
  "2024-05-24",
  "2024-05-25",
  "2024-05-30",
  "2024-05-31",
  "2024-06-06",
  "2024-06-07",
  "2024-06-08",
  "2024-06-19",
  "2024-06-20",
  "2024-06-21",
  "2024-08-29",
  "2024-08-30",
  "2024-10-25",
  "2024-10-26",
  "2024-10-27",
  "2025-01-08",
  "2025-01-09",
  "2025-01-28",
  "2025-01-29",
  "2025-01-30",
  "2025-04-17",
  "2025-07-10",
  "2025-07-11",
  "2025-07-12",
  "2025-09-19",
  "2025-10-30",
  "2025-10-31",
  "2025-11-01",
  "2025-11-21",
  "2026-02-27",
  "2026-05-14",
  "2026-05-15",
  "2026-05-16",
  "2026-05-17",
  "2026-08-28",
  "2026-11-09",
  "2026-11-10",
  "2026-11-11",
  "2026-11-12",
  "2026-11-13",
  "2026-11-14",
  "2026-11-15"
 ],
 "QQQ": [
  "2017-09-29",
  "2017-10-11",
  "2017-10-28",
  "2017-11-27",
  "2017-12-31",
  "2018-02-07",
  "2018-02-09",
  "2018-05-15",
  "2018-05-28",
  "2018-05-29",
  "2018-06-20",
  "2018-07-16",
  "2019-01-15",
  "2019-02-28",
  "2019-03-02",
  "2019-03-07",
  "2019-06-21",
  "2019-11-16",
  "2020-09-02",
  "2020-09-12",
  "2020-09-13",
  "2021-01-09",
  "2021-01-10",
  "2021-01-15",
  "2021-01-20",
  "2021-01-21",
  "2021-01-23",
  "2021-02-11",
  "2021-02-12",
  "2021-02-13",
  "2021-02-16",
  "2021-02-21",
  "2021-02-27",
  "2021-02-28",
  "2021-03-01",
  "2021-03-02",
  "2021-03-03",
  "2021-03-04",
  "2021-03-05",
  "2021-03-06",
  "2021-03-07",
  "2021-03-08",
  "2021-03-09",
  "2021-03-10",
  "2021-03-11",
  "2021-03-12",
  "2021-03-13",
  "2022-07-09",
  "2022-07-10",
  "2022-07-11",
  "2022-07-12",
  "2022-07-13",
  "2022-07-14",
  "2022-07-15",
  "2022-07-16",
  "2022-07-17",
  "2022-10-27",
  "2022-10-28",
  "2022-11-03",
  "2022-11-04",
  "2022-11-05",
  "2023-12-12",
  "2024-12-14",
  "2024-12-15",
  "2024-12-17",
  "2025-03-11",
  "2025-04-08",
  "2025-04-10"
 ],
 "SPY": [
  "2015-08-10",
  "2015-08-16",
  "2015-08-18",
  "2015-08-19",
  "2015-08-23",
  "2015-08-25",
  "2018-02-07",
  "2019-09-01",
  "2019-09-12",
  "2019-10-18",
  "2020-07-21",
  "2020-12-09",
  "2021-01-08",
  "2021-01-09",
  "2021-01-10",
  "2021-01-11",
  "2021-01-12",
  "2021-01-13",
  "2021-01-14",
  "2021-01-15",
  "2021-01-16",
  "2021-01-17",
  "2021-01-19",
  "2021-01-20",
  "2021-01-21",
  "2021-01-22",
  "2021-01-28",
  "2021-01-29",
  "2021-01-30",
  "2022-01-25",
  "2022-05-11",
  "2022-06-14",
  "2022-06-15",
  "2022-09-27",
  "2024-08-06",
  "2024-08-07",
  "2024-11-18",
  "2025-03-05",
  "2025-03-12",
  "2025-04-04",
  "2025-04-05",
  "2025-04-08",
  "2025-04-09",
  "2025-04-10",
  "2026-03-04"
 ]
}


class Challenger(ChampionBase):
    """The champion, but a coin flip for a stock on the 3 trading days after a 2x page-view spike is public."""

    def fit(self, data, as_of=None):
        super().fit(data, as_of)
        return self

    def _paused(self, symbols, dates):
        syms = np.array([str(s).upper() for s in symbols])
        days = pd.to_datetime(pd.Series(list(dates))).values.astype("datetime64[D]")
        out = np.zeros(len(syms), dtype=bool)
        for sym, public in PAGE_VIEW_SPIKE_PUBLIC_DATES.items():
            hit = np.where(syms == sym)[0]
            if not len(hit):
                continue
            for p in np.array(public, dtype="datetime64[D]"):
                after = np.busday_count(p + np.timedelta64(1, "D"), days[hit] + np.timedelta64(1, "D"))
                out[hit] |= (after >= 1) & (after <= 3)
        return out

    def predict_proba(self, rows):
        p = np.array(super().predict_proba(rows), dtype=float)
        p[self._paused(rows["symbol"], rows["date"])] = 0.5
        return p

    def forecast(self, rows):
        fc = super().forecast(rows)
        paused = self._paused([f.symbol for f in fc], [f.date for f in fc])
        return [Forecast(f.symbol, f.date, 0.5) if m else f for f, m in zip(fc, paused)]
