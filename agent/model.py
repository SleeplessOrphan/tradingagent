"""Forecast model: P(close in `horizon` trading days > close today).

Baseline: a few simple signals (recent returns, moving-average gaps, volatility,
RSI) fed into a standardised logistic regression, pooled across the watchlist.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAME = "logreg_baseline"
MODEL_VERSION = "v1"

FEATURES = [
    "ret_1", "ret_5", "ret_20", "gap_sma10", "gap_sma50",
    "sma10_vs_50", "vol_20", "vol_ratio", "rsi_14",
]


PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
# Known-in-advance calendar inputs (Fed, CPI, jobs, options expiry, holidays, earnings): see agent/events.py
from .events import EVENT_FEATURES  # noqa: E402
from .market import MARKET_FEATURES  # noqa: E402  (VIX, breadth, relative strength, ...: agent/market.py)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features for each date use only data up to and including that date's close."""
    c = df["close"]
    r = np.log(c).diff()
    sma10, sma50 = c.rolling(10).mean(), c.rolling(50).mean()
    vol20 = r.rolling(20).std() * np.sqrt(252)
    vol60 = r.rolling(60).std() * np.sqrt(252)
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    f = pd.DataFrame(index=df.index)
    f["ret_1"] = c.pct_change(1)
    f["ret_5"] = c.pct_change(5)
    f["ret_20"] = c.pct_change(20)
    f["gap_sma10"] = c / sma10 - 1
    f["gap_sma50"] = c / sma50 - 1
    f["sma10_vs_50"] = sma10 / sma50 - 1
    f["vol_20"] = vol20
    f["vol_ratio"] = vol20 / vol60
    f["rsi_14"] = (rsi - 50) / 50
    return f.replace([np.inf, -np.inf], np.nan)


def make_labels(df: pd.DataFrame, horizon: int) -> pd.Series:
    """1 if close `horizon` days ahead is higher. NaN where the future is unknown."""
    fut = df["close"].shift(-horizon)
    y = (fut > df["close"]).astype(float)
    y[fut.isna()] = np.nan
    return y


def build_dataset(prices: dict[str, pd.DataFrame], horizon: int) -> pd.DataFrame:
    """Long table: one row per (date, symbol) with features, label and label date."""
    rows = []
    for sym, df in prices.items():
        f = make_features(df)
        from .events import add_event_features, earnings_dates
        add_event_features(f, sym, horizon, earnings_dates(sym, allow_download=False))
        for col in PRICE_COLUMNS:  # raw daily bar, so challengers can build their own signals
            if col in df:
                f[col] = df[col].astype(float)
        # Google "stock market crash" searches vs usual, known at each close (agent/search_signal.py). Not in
        # FEATURES, so no model learns from it; a version may read it directly. NaN when missing or stale.
        from .search_signal import ratio as _search_ratio
        f["ev_crash_search"] = _search_ratio(f.index.values, "weekly")
        f["y"] = make_labels(df, horizon)
        # the date on which this row's label becomes known (used to prevent look-ahead)
        f["label_date"] = pd.Series(df.index, index=df.index).shift(-horizon)
        f["symbol"] = sym
        rows.append(f)
    data = pd.concat(rows).dropna(subset=FEATURES)
    data.index.name = "date"
    data = data.reset_index().sort_values(["date", "symbol"]).reset_index(drop=True)
    from .market import add_market_features
    return add_market_features(data)


@dataclass
class Forecast:
    symbol: str
    date: pd.Timestamp
    p_up: float

    @property
    def direction(self) -> str:
        return "up" if self.p_up >= 0.5 else "down"

    @property
    def confidence(self) -> float:
        """0 = coin flip, 1 = certain."""
        return abs(self.p_up - 0.5) * 2


class ForecastModel:
    """Baseline: logistic regression (registry key "logreg")."""

    key = "logreg"
    name = MODEL_NAME
    version = MODEL_VERSION
    retrain_every = 21

    def __init__(self, C: float = 0.5):
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
        self.fitted = False

    def fit(self, data: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "ForecastModel":
        """Fit on rows whose label was known by `as_of` (inclusive). No peeking."""
        train = data.dropna(subset=["y"])
        if as_of is not None:
            train = train[train["label_date"] <= as_of]
        if train["y"].nunique() < 2 or len(train) < 100:
            raise ValueError("not enough training data")
        self.pipe.fit(train[FEATURES].values, train["y"].values.astype(int))
        self.fitted = True
        return self

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(rows[FEATURES].values)[:, 1]

    def forecast(self, rows: pd.DataFrame) -> list[Forecast]:
        p = self.predict_proba(rows)
        return [Forecast(s, d, float(pi)) for s, d, pi in zip(rows["symbol"], rows["date"], p)]
