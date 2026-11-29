"""Google searches for "stock market crash" as a fear gauge (Kirsten, 29 Nov 2026: "nothing is off the table").

Research (branch signals-study, scores/signals_study.json): when ordinary people's searches for "stock market
crash" run at about twice their usual level, the champion's calls bought in the following days mostly lost.

Two series, both free from Google Trends and saved in data/signals/ (public data):
  google_trends.csv        weekly, 5 years (each week usable from the Monday after it ends)
  google_trends_daily.csv  daily, stitched from overlapping 8-month downloads (each day usable the day after)

ratio(...) is the reading known at a day's CLOSE, so a forecast made that evening can use it with no peeking:
  weekly: that week's figure / the median of the previous 26 weeks
  daily:  the last 7 days' average / the median 7-day average over the previous 182 days
If the saved series stops more than STALE_DAYS before a day (Google blocked the download, say), the reading
for that day is missing (NaN) and anything using it simply does nothing that day.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .config import ROOT

SIG_DIR = ROOT / "data" / "signals"
TERM = "stock market crash"
STALE_DAYS = 10


@lru_cache(maxsize=4)
def _series(kind: str) -> pd.Series:
    f = SIG_DIR / ("google_trends_daily.csv" if kind == "daily" else "google_trends.csv")
    if not f.exists():
        return pd.Series(dtype=float)
    d = pd.read_csv(f)
    if TERM not in d or "date" not in d:
        return pd.Series(dtype=float)
    s = pd.Series(d[TERM].astype(float).values, index=pd.to_datetime(d["date"])).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if kind == "daily":
        r7 = s.rolling(7, min_periods=5).mean()
        base = r7.rolling(182, min_periods=90).median().shift(1)
        ratio = (r7 / base).replace([np.inf, -np.inf], np.nan)
        ratio.index = ratio.index + pd.Timedelta(days=1)        # day d's figure is known on day d+1
    else:
        base = s.rolling(26, min_periods=13).median().shift(1)
        ratio = (s / base).replace([np.inf, -np.inf], np.nan)
        ratio.index = ratio.index + pd.Timedelta(days=8)        # week starting Sunday -> the Monday after it ends
    return ratio.dropna()


def ratio(dates, kind: str = "weekly") -> np.ndarray:
    """The reading known at each date's close (NaN when there is none, or the series is stale)."""
    r = _series(kind)
    d = pd.DatetimeIndex(pd.to_datetime(np.asarray(dates)))
    if r.empty:
        return np.full(len(d), np.nan)
    idx = np.searchsorted(r.index.values, d.values, side="right") - 1
    out = np.where(idx >= 0, r.values[np.clip(idx, 0, None)], np.nan)
    age = np.where(idx >= 0, (d.values - r.index.values[np.clip(idx, 0, None)]) / np.timedelta64(1, "D"), np.inf)
    limit = STALE_DAYS + (8 if kind == "weekly" else 1)
    return np.where(age <= limit, out, np.nan).astype(float)


def refresh(tries: int = 3) -> str:
    """Download the weekly 5-year series again (the daily trade run calls this before forecasting). Best-effort:
    on any failure the saved file is kept, and once it is STALE_DAYS old the version simply trades as v9."""
    import time
    try:
        from pytrends.request import TrendReq
    except ImportError:
        return "pytrends not installed"
    last = ""
    for k in range(tries):
        try:
            pt = TrendReq(hl="en-US", tz=300, timeout=(10, 30))      # no retries= (breaks on urllib3 2)
            pt.build_payload([TERM], timeframe="today 5-y", geo="US")
            d = pt.interest_over_time()
            if d is not None and len(d) > 200 and TERM in d:
                d = d[[TERM]].reset_index()
                SIG_DIR.mkdir(parents=True, exist_ok=True)
                d.to_csv(SIG_DIR / "google_trends.csv", index=False)
                _series.cache_clear()
                return f"ok: {len(d)} weeks to {pd.Timestamp(d['date'].max()).date()}"
            last = "empty reply"
        except Exception as e:  # noqa: BLE001 - never stop the trading run
            last = f"{type(e).__name__}: {str(e)[:150]}"
        time.sleep(15 * (k + 1))
    return "failed: " + last


if __name__ == "__main__":
    import sys
    if "--refresh" in sys.argv:
        print("crash searches:", refresh())
    r = ratio([pd.Timestamp.today().normalize()], "weekly")[0]
    print("crash searches vs usual (known now):", None if np.isnan(r) else round(float(r), 2))
