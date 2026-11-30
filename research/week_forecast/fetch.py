"""Download the free public inputs for the next-week market-type forecaster (run inside GitHub Actions).

Writes research/week_forecast/data/:
  prices.csv   daily closes of the S&P 500 index (^GSPC), VIX, VIX3M, 10-year yield (^TNX) from 2004 (Yahoo, free)
  fomc.csv / cpi.csv / jobs.csv   dates of Fed decisions, inflation and jobs reports (Fed and BLS websites)
  ipos.csv     every priced US IPO from Nasdaq's public IPO calendar, with deal size
No option prices and no paid vendor data. Each source is tried on its own and logged; one failing does not stop the rest.
Run: python -m research.week_forecast.fetch
"""
from __future__ import annotations

import json
import re
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).parent / "data"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36",
      "Accept-Language": "en-US,en;q=0.9"}
LOG: dict = {}


def prices() -> None:
    import yfinance as yf
    frames = {}
    for tick in ("^GSPC", "^VIX", "^VIX3M", "^TNX"):
        for attempt in range(3):
            try:
                d = yf.download(tick, start="2004-01-01", progress=False, auto_adjust=False)
                c = d["Close"]
                c = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
                if len(c):
                    frames[tick.strip("^")] = c
                    break
            except Exception as e:  # noqa: BLE001
                print("prices", tick, e)
            time.sleep(5)
    df = pd.DataFrame(frames)
    df.index.name = "date"
    df.to_csv(OUT / "prices.csv")
    LOG["prices"] = {k: [str(v.dropna().index.min().date()), str(v.dropna().index.max().date()), int(v.notna().sum())]
                     for k, v in df.items()}


def _get(url: str) -> str:
    r = requests.get(url, headers=UA, timeout=40)
    r.raise_for_status()
    return r.text


MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}


def bls(series: str, name: str) -> None:
    """BLS keeps a page listing every past release of each news release, with its date."""
    try:
        html = _get(f"https://www.bls.gov/bls/news-release/{series}.htm")
        found = set()
        for m in re.finditer(r"(January|February|March|April|May|June|July|August|September|October|November|"
                             r"December)\s+(\d{1,2}),\s+(\d{4})", html):
            mo, dy, yr = MONTHS[m.group(1).lower()], int(m.group(2)), int(m.group(3))
            if 2004 <= yr <= 2027:
                found.add(date(yr, mo, dy))
        # the page lists release dates; month names of the data period appear as "January 2010" without a day
        s = sorted(found)
        pd.Series([d.isoformat() for d in s], name="date").to_csv(OUT / f"{name}.csv", index=False)
        LOG[name] = {"n": len(s), "first": str(s[0]) if s else None, "last": str(s[-1]) if s else None, "src": "bls"}
    except Exception as e:  # noqa: BLE001
        LOG[name] = {"error": str(e)[:200]}


def fomc() -> None:
    """Fed decision days: the last day of each scheduled meeting, from the Fed's per-year history pages."""
    found = set()
    errs = []
    for yr in range(2004, 2021):
        try:
            html = _get(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{yr}.htm")
            # headings look like "January 27-28 Meeting - 2009" or "April/May 30-1 Meeting - 2019"
            for m in re.finditer(r"([A-Z][a-z]+)(?:/([A-Z][a-z]+))?\s+(\d{1,2})(?:-(\d{1,2}))?\s+(?:\(unscheduled\)\s+)?"
                                 r"(Meeting|Conference Call)\s*-\s*(\d{4})", html):
                if m.group(5) != "Meeting":
                    continue
                m1, m2, d1, d2, y = m.group(1), m.group(2), m.group(3), m.group(4), int(m.group(6))
                mon = MONTHS.get((m2 or m1).lower())
                if mon is None:
                    continue
                found.add(date(y, mon, int(d2 or d1)))
        except Exception as e:  # noqa: BLE001
            errs.append(f"{yr}: {str(e)[:80]}")
        time.sleep(1)
    try:  # recent years are on the calendars page
        html = _get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm")
        for blk in re.finditer(r"(\d{4}) FOMC Meetings(.*?)(?=\d{4} FOMC Meetings|$)", html, re.S):
            yr = int(blk.group(1))
            for m in re.finditer(r'fomc-meeting__month[^>]*>\s*<strong>([A-Za-z/]+)</strong>.*?fomc-meeting__date[^>]*>'
                                 r'\s*(\d{1,2})(?:-(\d{1,2}))?', blk.group(2), re.S):
                mon = MONTHS.get(m.group(1).split("/")[-1].lower())
                if mon:
                    found.add(date(yr, mon, int(m.group(3) or m.group(2))))
    except Exception as e:  # noqa: BLE001
        errs.append(f"calendars: {str(e)[:80]}")
    s = sorted(found)
    pd.Series([d.isoformat() for d in s], name="date").to_csv(OUT / "fomc.csv", index=False)
    LOG["fomc"] = {"n": len(s), "first": str(s[0]) if s else None, "last": str(s[-1]) if s else None, "errors": errs[:10]}


def _money(x) -> float:
    try:
        return float(str(x).replace("$", "").replace(",", ""))
    except ValueError:
        return float("nan")


def ipos() -> None:
    rows, errs = [], []
    today = date.today()
    for yr in range(2004, today.year + 1):
        for mo in range(1, 13):
            if date(yr, mo, 1) > today:
                break
            url = f"https://api.nasdaq.com/api/ipo/calendar?date={yr}-{mo:02d}"
            for attempt in range(3):
                try:
                    r = requests.get(url, headers={**UA, "Accept": "application/json"}, timeout=30)
                    j = r.json()
                    priced = ((j.get("data") or {}).get("priced") or {}).get("rows") or []
                    for p in priced:
                        rows.append({"date": p.get("pricedDate"), "symbol": p.get("proposedTickerSymbol"),
                                     "name": p.get("companyName"), "exchange": p.get("proposedExchange"),
                                     "price": _money(p.get("proposedSharePrice")),
                                     "shares": _money(p.get("sharesOffered")), "deal_size": _money(p.get("dollarValueOfSharesOffered"))})
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 2:
                        errs.append(f"{yr}-{mo:02d}: {str(e)[:60]}")
                    time.sleep(2)
            time.sleep(0.4)
    df = pd.DataFrame(rows)
    if len(df):
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
        df = df.dropna(subset=["date"]).drop_duplicates()
    df.to_csv(OUT / "ipos.csv", index=False)
    LOG["ipos"] = {"n": len(df), "first": str(df["date"].min()) if len(df) else None,
                   "last": str(df["date"].max()) if len(df) else None, "errors": errs[:10], "n_errors": len(errs)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for step in (prices, fomc, lambda: bls("cpi", "cpi"), lambda: bls("empsit", "jobs"), ipos):
        try:
            step()
        except Exception as e:  # noqa: BLE001
            print("step failed", e)
    LOG["fetched_at"] = datetime.utcnow().isoformat()
    (OUT / "fetch_log.json").write_text(json.dumps(LOG, indent=1))
    print(json.dumps(LOG, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
