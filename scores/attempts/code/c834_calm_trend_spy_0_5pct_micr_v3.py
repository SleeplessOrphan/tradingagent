from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agent.model import FEATURES, Forecast


class Challenger:
    """Champion model plus a calm-uptrend SPY call overlay (stronger filter variant).

    Note: the strategy dict is global, so the overlay uses the shared single-option settings.
    """
    strategy = {'structure': 'single', 'up_threshold': 0.5, 'hold_days': 15, 'stop_loss_pct': 0.5,
                'target_dte': 35, 'min_dte': 25, 'max_dte': 50, 'strike_offset_pct': 0.02,
                'risk_per_trade_pct': 0.0218, 'max_open_positions': 6}
    name = "calm_spy_strong"
    version = "v1"
    retrain_every = 21

    VOL_WINDOW = 20
    PCT_WINDOW = 100
    PCT_Q = 0.75
    PCT_Q_RECOVER = 0.82
    RET_WINDOW = 60
    MIN_HIST = 50
    LGB_WEIGHT = 0.92
    RECENT_WEIGHT = 0.30
    RECENT_DAYS = 252
    LR_C = 0.1

    SPY = "SPY"
    VRP_MARGIN = 2.0
    IVR_MIN = 0.40
    IVR_WINDOW = 252
    IVR_MIN_HIST = 60

    TECH = ("AAPL", "MSFT", "NVDA", "QQQ")
    BASE_UP = 0.5
    CHAMP_UP = 0.58
    NEUTRAL = 0.46
    DOWN_T = 0.42
    HURDLE = 0.512
    TECH_VOL_T = 0.28
    TECH_VIX_T = 20.0

    # calm-uptrend SPY overlay settings (stronger filter)
    OV_SMA = 50
    OV_FAST = 20
    OV_VOL_T = 0.12          # annualised 20d realised vol must be below this
    OV_P = 0.65              # bullish probability fed to the strategy when overlay fires
    OV_REQUIRE_FAST = True   # also require SMA20 > SMA50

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
        self.hist = {}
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

    def fit(self, data: pd.DataFrame, as_of=None) -> "Challenger":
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
        self._build_hist(data)
        self._build_vix(data)
        return self

    def _build_hist(self, data: pd.DataFrame) -> None:
        # all series are trailing rolling stats, so a lookup at index i only uses data up to i
        self.hist = {}
        for sym, g in data.groupby("symbol"):
            g = g.sort_values("date")
            d = pd.to_datetime(g["date"]).values.astype("datetime64[ns]")
            close = g["close"].astype(float)
            vol = (g["ret_1"].astype(float)
                   .rolling(self.VOL_WINDOW, min_periods=self.VOL_WINDOW).std()
                   * np.sqrt(252.0))
            sma = close.rolling(self.OV_SMA, min_periods=self.OV_SMA).mean()
            sma_f = close.rolling(self.OV_FAST, min_periods=self.OV_FAST).mean()
            self.hist[sym] = (d, vol.values, close.values, sma.values, sma_f.values)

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
        self.vix_dates = s.index.values.astype("datetime64[ns]")
        self.vix_vals = s.values.astype(float)

    @staticmethod
    def _idx(h, date) -> int:
        """Index of the last bar dated on or before `date` (-1 if none)."""
        return int(np.searchsorted(h[0], date, side="right")) - 1

    def _stand_aside(self, h, i) -> bool:
        vol = h[1]
        close = h[2]
        cur = vol[i]
        window = vol[max(0, i - self.PCT_WINDOW):i]
        window = window[~np.isnan(window)]
        if np.isnan(cur) or len(window) < self.MIN_HIST:
            return False
        j = i - self.RET_WINDOW
        recovering = bool(j >= 0 and close[j] > 0 and close[i] / close[j] - 1.0 > 0.0)
        q = self.PCT_Q_RECOVER if recovering else self.PCT_Q
        return bool(cur > float(np.quantile(window, q)))

    def _calm_uptrend(self, h, i) -> bool:
        vol, close, sma, sma_f = h[1], h[2], h[3], h[4]
        if np.isnan(vol[i]) or np.isnan(sma[i]):
            return False
        if not (close[i] > sma[i]):
            return False
        if vol[i] >= self.OV_VOL_T:
            return False
        if self.OV_REQUIRE_FAST and not (sma_f[i] > sma[i]):
            return False
        return True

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
        spy = self.hist.get(self.SPY)
        if spy is None:
            return False
        i = self._idx(spy, date)
        if i < 0 or np.isnan(spy[1][i]):
            return False
        rv = float(spy[1][i]) * 100.0
        if vix_now < rv + self.VRP_MARGIN:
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
        dates = pd.to_datetime(rows["date"]).values.astype("datetime64[ns]")
        syms = rows["symbol"].astype(str).values
        n = len(p)
        vix = rows["mk_vix"].astype(float).values if "mk_vix" in rows else np.full(n, np.nan)
        for k in range(n):
            sym = syms[k]
            date = dates[k]
            v = float(vix[k])
            pk = float(p[k])
            h = self.hist.get(sym)
            i = self._idx(h, date) if h is not None else -1
            if i < 0:
                p[k] = self.NEUTRAL
                continue

            if sym == self.SPY:
                if self._calm_uptrend(h, i):
                    # calm uptrend overlay: always-in bullish SPY call
                    p[k] = max(pk, self.OV_P)
                elif self._deflow_ok(date, v):
                    p[k] = pk if (pk >= self.CHAMP_UP or pk <= self.DOWN_T) else self.NEUTRAL
                else:
                    p[k] = self.NEUTRAL
                continue

            if sym in self.TECH:
                hi_vol = bool(h[1][i] >= self.TECH_VOL_T) or (not np.isnan(v) and v >= self.TECH_VIX_T)
                thr = self.HURDLE if hi_vol else self.BASE_UP
            else:
                if self._stand_aside(h, i):
                    p[k] = self.NEUTRAL
                    continue
                thr = self.CHAMP_UP

            p[k] = pk if (pk >= thr or pk <= self.DOWN_T) else self.NEUTRAL
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
