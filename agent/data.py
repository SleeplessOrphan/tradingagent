"""Daily price data for the watchlist.

Sources, in order of preference:
  - "alpaca":    Alpaca market data (needs ALPACA_API_KEY / ALPACA_SECRET_KEY, free IEX feed)
  - "yfinance":  Yahoo Finance, no keys needed
  - "synthetic": random-walk prices for offline tests and demos
"auto" tries alpaca, then yfinance.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .config import CACHE_DIR, WATCHLIST

log = logging.getLogger(__name__)


def load_prices(
    symbols: tuple[str, ...] | list[str] = WATCHLIST,
    years: float = 5.0,
    source: str = "auto",
    use_cache: bool = True,
) -> dict[str, pd.DataFrame]:
    """Return {symbol: DataFrame[open, high, low, close, volume]} indexed by date."""
    symbols = list(symbols)
    if source == "synthetic":
        return synthetic_prices(symbols, years)
    sources = ["alpaca", "yfinance"] if source == "auto" else [source]
    last_err: Exception | None = None
    for src in sources:
        if src == "alpaca" and not _alpaca_keys():
            continue
        try:
            fetch = _fetch_alpaca if src == "alpaca" else _fetch_yfinance
            out = {s: df for s, df in fetch(symbols, years).items() if len(df) > 50}
            missing = [s for s in symbols if s not in out]
            if any(s in WATCHLIST for s in missing):
                raise RuntimeError(f"{src} returned too little data for {missing}")
            if missing:
                log.warning("dropping symbols with no data: %s", missing)
            if use_cache:
                _write_cache(out)
            return out
        except Exception as exc:  # fall through to the next source
            log.warning("price source %s failed: %s", src, exc)
            last_err = exc
    if use_cache:
        cached = _read_cache(symbols)
        if cached:
            log.warning("using cached prices")
            return cached
    raise RuntimeError(f"could not load prices: {last_err}")


def completed_bars(prices: dict[str, pd.DataFrame], now: datetime | None = None) -> dict[str, pd.DataFrame]:
    """Drop today's bar while the US session is still running.

    During market hours Alpaca and Yahoo already return a bar for today built from the trading so far
    (15 minutes of it at the morning run). The backtest forecasts from YESTERDAY's full close and trades
    at today's open, so live runs must do the same or the model sees different numbers from the ones it
    was tested on. After 16:15 New York time today's bar counts as complete."""
    import zoneinfo

    ny = (now or datetime.now(timezone.utc)).astimezone(zoneinfo.ZoneInfo("America/New_York"))
    if (ny.hour, ny.minute) >= (16, 15):
        return prices
    today = pd.Timestamp(ny.date())
    out = {}
    for sym, df in prices.items():
        idx = pd.DatetimeIndex(df.index)
        idx = idx.tz_convert("America/New_York").tz_localize(None) if idx.tz is not None else idx
        out[sym] = df[idx.normalize() < today]
    return out


def _alpaca_keys() -> tuple[str, str] | None:
    k, s = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    return (k, s) if k and s else None


def _fetch_alpaca(symbols: list[str], years: float) -> dict[str, pd.DataFrame]:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    key, secret = _alpaca_keys()  # type: ignore[misc]
    client = StockHistoricalDataClient(key, secret)
    start = datetime.now(timezone.utc) - timedelta(days=int(365.25 * years) + 5)
    req = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=start,
        adjustment=Adjustment.ALL,
        feed=DataFeed.IEX,
    )
    bars = client.get_stock_bars(req).df
    out = {}
    for sym in symbols:
        if sym not in bars.index.get_level_values("symbol"):
            continue
        df = bars.xs(sym, level="symbol")[["open", "high", "low", "close", "volume"]].copy()
        df.index = pd.to_datetime(df.index).tz_convert("America/New_York").normalize().tz_localize(None)
        out[sym] = df[~df.index.duplicated(keep="last")].sort_index()
    return out


def _fetch_yfinance(symbols: list[str], years: float) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    period_days = int(365.25 * years) + 5
    raw = yf.download(
        symbols, period=f"{period_days}d", interval="1d",
        auto_adjust=True, progress=False, group_by="ticker",
    )
    out = {}
    for sym in symbols:
        if isinstance(raw.columns, pd.MultiIndex) and sym not in raw.columns.get_level_values(0):
            continue
        df = raw[sym] if isinstance(raw.columns, pd.MultiIndex) else raw
        df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        out[sym] = df.sort_index()
    return out


def synthetic_prices(symbols: list[str], years: float, seed: int = 7) -> dict[str, pd.DataFrame]:
    """Geometric random walk with mild momentum, for tests and offline demos."""
    rng = np.random.default_rng(seed)
    n = int(252 * years)
    end = pd.Timestamp.today().normalize()
    idx = pd.bdate_range(end=end, periods=n)
    out = {}
    for i, sym in enumerate(symbols):
        vol = 0.010 + 0.003 * (i % 5)
        shocks = rng.normal(0.0004, vol, n)
        rets = np.empty(n)
        rets[0] = shocks[0]
        for t in range(1, n):  # a little autocorrelation so the model has something to find
            rets[t] = 0.08 * rets[t - 1] + shocks[t]
        close = 100 * (1 + i % 5) * np.exp(np.cumsum(rets))
        high = close * (1 + np.abs(rng.normal(0, vol / 2, n)))
        low = close * (1 - np.abs(rng.normal(0, vol / 2, n)))
        open_ = np.r_[close[0], close[:-1]]
        out[sym] = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close,
             "volume": rng.integers(1_000_000, 5_000_000, n)},
            index=idx,
        )
    return out


def _write_cache(data: dict[str, pd.DataFrame]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for sym, df in data.items():
        df.to_csv(CACHE_DIR / f"{sym}.csv")


def _read_cache(symbols: list[str]) -> dict[str, pd.DataFrame] | None:
    out = {}
    for sym in symbols:
        p = CACHE_DIR / f"{sym}.csv"
        if not p.exists():
            return None
        out[sym] = pd.read_csv(p, index_col=0, parse_dates=True)
    return out
