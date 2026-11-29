"""Known-in-advance ("known future") calendar inputs.

Every feature here is something a trader knows ahead of time, so using it is not look-ahead:
  - FOMC rate decisions, CPI releases and monthly jobs reports: official schedules, published
    about a year in advance (agent/event_dates.json, from federalreserve.gov and bls.gov);
  - monthly options expiry: the third Friday of the month (Thursday if that Friday is a holiday);
  - US market holidays: fixed rules (NYSE calendar);
  - company earnings dates: from Yahoo Finance via yfinance (free). Companies announce the date a few
    weeks ahead, so the "days to earnings" countdown is only switched on within EARNINGS_VISIBLE_DAYS
    trading days of the report. Further out it reads as "not known yet".
No paid data is used. IPO calendars have no free historical source, so they are not included.

Each feature counts TRADING days (weekdays that are not market holidays) and is capped at CAP.
"""
from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday)

from .config import CACHE_DIR

DATES_FILE = Path(__file__).resolve().parent / "event_dates.json"
CAP = 30                     # countdowns stop at 30 trading days ("not soon")
EARNINGS_VISIBLE_DAYS = 20   # earnings dates count as known only within 20 trading days of the report

EVENT_FEATURES = [
    "ev_days_to_fomc", "ev_days_to_cpi", "ev_days_to_jobs", "ev_days_to_opex", "ev_days_to_holiday",
    "ev_days_to_earnings", "ev_days_since_earnings", "ev_macro_in_week",
]


class NYSECalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


@lru_cache(maxsize=1)
def holidays(start: str = "2010-01-01", end: str = "2030-12-31") -> np.ndarray:
    return NYSECalendar().holidays(start, end).values.astype("datetime64[D]")


@lru_cache(maxsize=1)
def macro_dates() -> dict[str, np.ndarray]:
    raw = json.loads(DATES_FILE.read_text()) if DATES_FILE.exists() else {}
    return {k: np.array(sorted(set(raw.get(k, []))), dtype="datetime64[D]") for k in ("fomc", "cpi", "jobs")}


def opex_dates(start: str = "2010-01-01", end: str = "2030-12-31") -> np.ndarray:
    fridays = pd.date_range(start, end, freq="WOM-3FRI").values.astype("datetime64[D]")
    hol = set(holidays().tolist())
    return np.array([d - np.timedelta64(1, "D") if d in hol else d for d in fridays.tolist()], dtype="datetime64[D]")


def _countdown(days: np.ndarray, events: np.ndarray, hol: np.ndarray) -> np.ndarray:
    """Trading days from each day to the next event on or after it (0 = today), capped."""
    if not len(events):
        return np.full(len(days), CAP, dtype=float)
    idx = np.searchsorted(events, days, side="left")
    out = np.full(len(days), CAP, dtype=float)
    ok = idx < len(events)
    nxt = events[np.minimum(idx, len(events) - 1)]
    out[ok] = np.minimum(np.busday_count(days[ok], nxt[ok], holidays=hol), CAP)
    return out


def _since(days: np.ndarray, events: np.ndarray, hol: np.ndarray) -> np.ndarray:
    """Trading days since the last event strictly before each day, capped."""
    if not len(events):
        return np.full(len(days), CAP, dtype=float)
    idx = np.searchsorted(events, days, side="left") - 1
    out = np.full(len(days), CAP, dtype=float)
    ok = idx >= 0
    prev = events[np.maximum(idx, 0)]
    out[ok] = np.minimum(np.busday_count(prev[ok], days[ok], holidays=hol), CAP)
    return out


def earnings_dates(symbol: str, allow_download: bool = True) -> np.ndarray:
    """Past and announced earnings dates for a stock (empty for funds or when unavailable).
    Cached in data/cache/earnings/<symbol>.json."""
    cache = CACHE_DIR / "earnings" / f"{symbol}.json"
    if cache.exists():
        age = (pd.Timestamp.now() - pd.Timestamp(cache.stat().st_mtime, unit="s")).days
        if age < 7 or not allow_download:
            return np.array(json.loads(cache.read_text()), dtype="datetime64[D]")
    if not allow_download:
        return np.array([], dtype="datetime64[D]")
    dates: list[str] = []
    try:
        import yfinance as yf

        df = yf.Ticker(symbol).get_earnings_dates(limit=60)
        if df is not None and len(df):
            dates = sorted({str(pd.Timestamp(d).date()) for d in df.index})
    except Exception:
        dates = []
    if dates or not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(dates))
    return np.array(dates, dtype="datetime64[D]")


def add_event_features(frame: pd.DataFrame, symbol: str, horizon: int = 5,
                       earnings: np.ndarray | None = None) -> pd.DataFrame:
    """Add EVENT_FEATURES to one symbol's feature frame (indexed by date). Only calendar facts."""
    days = frame.index.values.astype("datetime64[D]")
    hol = holidays()
    m = macro_dates()
    frame["ev_days_to_fomc"] = _countdown(days, m["fomc"], hol)
    frame["ev_days_to_cpi"] = _countdown(days, m["cpi"], hol)
    frame["ev_days_to_jobs"] = _countdown(days, m["jobs"], hol)
    frame["ev_days_to_opex"] = _countdown(days, opex_dates(), hol)
    frame["ev_days_to_holiday"] = _countdown(days, hol, hol)
    e = earnings if earnings is not None else np.array([], dtype="datetime64[D]")
    to_e = _countdown(days, e, hol)
    to_e[to_e > EARNINGS_VISIBLE_DAYS] = CAP     # not announced yet that far ahead
    frame["ev_days_to_earnings"] = to_e
    frame["ev_days_since_earnings"] = _since(days, e, hol)
    frame["ev_macro_in_week"] = ((frame["ev_days_to_fomc"] < horizon).astype(int)
                                 + (frame["ev_days_to_cpi"] < horizon).astype(int)
                                 + (frame["ev_days_to_jobs"] < horizon).astype(int)).astype(float)
    # Google "stock market crash" searches vs usual (agent/search_signal.py). Not in EVENT_FEATURES, so no
    # existing model learns from it; a version may read it directly (NaN when the saved series is missing/stale).
    from .search_signal import ratio as _search_ratio
    frame["ev_crash_search"] = _search_ratio(frame.index.values, "weekly")
    frame["ev_crash_search_d"] = _search_ratio(frame.index.values, "daily")
    return frame


def upcoming(today: date | None = None, symbols=()) -> list[dict]:
    """Next scheduled events, for the dashboard."""
    t = np.datetime64(today or date.today(), "D")
    m = macro_dates()
    rows = []
    for name, arr in (("Fed rate decision", m["fomc"]), ("CPI inflation report", m["cpi"]),
                      ("Jobs report", m["jobs"]), ("Monthly options expiry", opex_dates()),
                      ("Market holiday", holidays())):
        nxt = arr[arr >= t]
        if len(nxt):
            rows.append({"event": name, "date": str(nxt[0])})
    return sorted(rows, key=lambda r: r["date"])


def prefetch_earnings(symbols) -> None:
    """Download earnings dates into the cache (run by the parent process, which has network access).
    The dataset builder only reads the cache, so backtests are repeatable and offline runs still work."""
    for sym in symbols:
        try:
            earnings_dates(sym, allow_download=True)
        except Exception:
            pass
    try:  # market-wide inputs (VIX, 10-year yield, dollar): agent/market.py
        from .market import prefetch
        prefetch()
    except Exception as e:
        print("market data prefetch failed:", e)
