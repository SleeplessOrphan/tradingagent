import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from agent.model import FEATURES, PRICE_COLUMNS, Forecast

_X_COLS = ["vol_pct", "adx_lag1", "macd_slope_lag1", "mom_z10"]


def _causal_features(df):
    parts = []
    for sym, g in df.groupby("symbol", sort=False):
        g = g.sort_values("date", kind="mergesort")
        c = g["close"].astype(float)
        h = g["high"].astype(float)
        l = g["low"].astype(float)
        vol = g["vol_20"].astype(float)
        prev_c = c.shift(1)

        # 14-bar ADX (Wilder-style smoothing), lagged one bar
        up = h.diff()
        dn = -l.diff()
        plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=g.index)
        minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=g.index)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        pdi = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan)
        mdi = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan)
        dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
        adx = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        adx_lag1 = adx.shift(1)

        # 12/26/9 MACD histogram slope over 3 bars, lagged one bar, normalised by price
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        sig = macd.ewm(span=9, adjust=False).mean()
        hist = (macd - sig) / c
        slope = hist - hist.shift(3)
        macd_slope_lag1 = slope.shift(1)

        # 10-day momentum z-score (trailing 60-bar normalisation)
        r10 = c / c.shift(10) - 1
        mu = r10.rolling(60, min_periods=30).mean()
        sd = r10.rolling(60, min_periods=30).std()
        mom_z10 = (r10 - mu) / sd.replace(0, np.nan)

        # trailing volatility percentile of the champion's vol_20 feature
        vol_pct = vol.rolling(252, min_periods=60).rank(pct=True)

        part = pd.DataFrame({
            "date": g["date"].values,
            "symbol": g["symbol"].values,
            "vol_pct": vol_pct.values,
            "adx_lag1": adx_lag1.values,
            "macd_slope_lag1": macd_slope_lag1.values,
            "mom_z10": mom_z10.values,
        })
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    return out.drop_duplicates(subset=["date", "symbol"]).set_index(["date", "symbol"])


class Challenger:
    name = "adx_macd_logit_c"
    version = "v1"
    retrain_every = 21
    strategy = {
        "horizon_days": 5,
        "up_threshold": 0.60,
        "down_threshold": 0.40,
        "direction": "both",
        "structure": "debit",
        "strike_offset_pct": 0.0,
        "spread_width_pct": 0.04,
        "target_dte": 28,
        "min_dte": 22,
        "max_dte": 35,
        "hold_days": 7,
        "profit_take_pct": 0.6,
        "stop_loss_pct": 0.40,
        "risk_per_trade_pct": 0.015,
        "max_open_positions": 5,
    }

    def __init__(self):
        self.model = None
        self.mu = None
        self.sd = None
        self._feat = None
        self.fitted = False

    def _lookup(self, rows):
        keys = pd.MultiIndex.from_arrays([rows["date"].values, rows["symbol"].values],
                                         names=["date", "symbol"])
        X = self._feat.reindex(keys)[_X_COLS].astype(float).values
        return X

    def fit(self, data, as_of=None):
        self._feat = _causal_features(data)
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        X = self._lookup(train)
        y = train["y"].values.astype(int)
        ok = np.isfinite(X).all(axis=1)
        X, y = X[ok], y[ok]
        self.model = None
        if len(y) < 500 or len(np.unique(y)) < 2:
            self.fitted = False
            return self
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        Xs = (X - self.mu) / self.sd
        self.model = LogisticRegression(C=0.3, penalty="l2", max_iter=1000, random_state=7)
        self.model.fit(Xs, y)
        self.fitted = True
        return self

    def predict_proba(self, rows):
        n = len(rows)
        if self.model is None or self._feat is None:
            return np.full(n, 0.5)
        X = self._lookup(rows)
        Xs = (X - self.mu) / self.sd
        missing = ~np.isfinite(Xs)
        Xs[missing] = 0.0
        p = self.model.predict_proba(Xs)[:, 1]
        return np.clip(p, 0.0, 1.0)

    def forecast(self, rows):
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
