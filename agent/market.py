"""Market-wide inputs, known at each day's close (free data, no look-ahead).

  mk_vix          VIX, the market's "fear gauge" (implied volatility of the S&P 500, Yahoo ^VIX)
  mk_vix_term     VIX / VIX3M: above 1 = short-term fear higher than 3-month fear (stress)
  mk_vix_chg5     5-day % change in VIX
  mk_tnx_chg20    20-day change in the 10-year Treasury yield (Yahoo ^TNX, in yield points)
  mk_usd_ret20    20-day return of the US dollar (UUP fund)
  mk_breadth      share of the symbols in the data trading above their 50-day average that day
  mk_rel_strength the symbol's 20-day return minus SPY's (sector / stock relative strength)
  mk_rv_iv        the symbol's realised volatility (20 days) divided by VIX/100 (cheap vs dear options)

VIX, VIX3M, the 10-year yield and the dollar come from Yahoo Finance via yfinance and are cached in
data/cache/market/ by the parent process (which has network access); build_dataset only reads the cache,
so evaluation is repeatable and offline. If the cache is missing those columns are NaN (LightGBM and
the trend model handle NaN). Breadth and relative strength come from the prices already loaded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CACHE_DIR

MARKET_FEATURES = ["mk_vix", "mk_vix_term", "mk_vix_chg5", "mk_tnx_chg20", "mk_usd_ret20",
                   "mk_breadth", "mk_rel_strength", "mk_rv_iv"]
TICKERS = {"vix": "^VIX", "vix3m": "^VIX3M", "tnx": "^TNX", "usd": "UUP"}
DIR = CACHE_DIR / "market"


def prefetch(years: float = 12.0) -> None:
    """Download the daily closes into the cache (parent process only). Keeps the old file on failure."""
    import yfinance as yf

    DIR.mkdir(parents=True, exist_ok=True)
    start = (pd.Timestamp.today() - pd.Timedelta(days=int(365.25 * years))).date().isoformat()
    for name, ticker in TICKERS.items():
        try:
            df = yf.download(ticker, start=start, progress=False, auto_adjust=False)
            if df is None or df.empty:
                continue
            close = df["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            out = pd.DataFrame({"date": pd.to_datetime(close.index).tz_localize(None).normalize(),
                                "close": close.astype(float).values}).dropna()
            if len(out) > 100:
                out.to_csv(DIR / f"{name}.csv", index=False)
        except Exception as e:  # informational; features become NaN
            print(f"market data {ticker} unavailable: {e}")


def load() -> pd.DataFrame:
    """Cached closes as columns (vix, vix3m, tnx, usd), indexed by date. Empty if nothing is cached."""
    cols = {}
    for name in TICKERS:
        f = DIR / f"{name}.csv"
        if f.exists():
            try:
                s = pd.read_csv(f, parse_dates=["date"]).set_index("date")["close"]
                cols[name] = s[~s.index.duplicated()]
            except Exception:
                pass
    return pd.DataFrame(cols).sort_index()


def add_market_features(data: pd.DataFrame, market: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add MARKET_FEATURES to the long table from build_dataset (columns date, symbol, ret_20, gap_sma50, vol_20)."""
    m = load() if market is None else market
    dates = pd.DatetimeIndex(sorted(data["date"].unique()))
    ctx = pd.DataFrame(index=dates)
    if not m.empty:
        m = m.reindex(m.index.union(dates)).sort_index().ffill().reindex(dates)
        if "vix" in m:
            ctx["mk_vix"] = m["vix"]
            ctx["mk_vix_chg5"] = m["vix"].pct_change(5)
            if "vix3m" in m:
                ctx["mk_vix_term"] = m["vix"] / m["vix3m"]
        if "tnx" in m:
            ctx["mk_tnx_chg20"] = m["tnx"].diff(20)
        if "usd" in m:
            ctx["mk_usd_ret20"] = m["usd"].pct_change(20)
    ctx["mk_breadth"] = (data.assign(up=(data["gap_sma50"] > 0).astype(float)).groupby("date")["up"].mean()
                         .reindex(dates))
    spy = data[data["symbol"] == "SPY"].set_index("date")["ret_20"]
    ctx = ctx.reindex(columns=[c for c in MARKET_FEATURES if c not in ("mk_rel_strength", "mk_rv_iv")])
    out = data.merge(ctx, left_on="date", right_index=True, how="left")
    out["mk_rel_strength"] = out["ret_20"] - out["date"].map(spy)
    out["mk_rv_iv"] = out["vol_20"] / (out["mk_vix"] / 100.0)
    out[MARKET_FEATURES] = out[MARKET_FEATURES].replace([np.inf, -np.inf], np.nan).astype(float)
    return out
