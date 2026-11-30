"""Snapshots of the option chain (bid, ask and implied volatility) for our 23 names, to measure real trading costs.

Kirsten (30 Nov 2026): "We need to measure real trading costs so please capture those ... at open, middle of
trading day and close." Historical daily bars (agent/real_options.py) only give one traded price per day, never the
bid and ask, and quotes cannot be downloaded later, so this saves them as they happen.

Each run saves ONE snapshot for one slot of the US trading day (New York time, so it follows US daylight saving):
    open   09:30-10:59   mid   12:00-13:59   close   15:30-15:59
For every name: the stock's price and quote, then every call and put that expires within 60 days on a Friday
(weekly and monthly expiries; SPY/QQQ/IWM's Monday-Thursday dailies are left out to keep the size down), with a
strike within 10% of the stock price. Per contract: bid, ask, their sizes and time, last trade, implied
volatility, delta and the day's volume.

Alpaca's free plan gives the "indicative" option feed: delayed (about 15 minutes) and derived from the official
exchange feed, good for measuring spreads but not exact to the cent.

The plain file (data/option_chains/, never committed) is encrypted into data/vendor/option_chains/ by the workflow,
like every other market data we don't own. A short public summary (row counts and median spreads only, no prices)
goes to research/results/option_spreads.md.

Run:  python -m research.chain_snapshot [--slot open|mid|close] [--force]
Needs ALPACA_API_KEY / ALPACA_SECRET_KEY. Free data, no AI calls.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PLAIN = ROOT / "data" / "option_chains"
VENDOR = ROOT / "data" / "vendor" / "option_chains"
SUMMARY = ROOT / "research" / "results" / "option_spreads.md"
NY = ZoneInfo("America/New_York")
OPT_SNAPSHOTS = "https://data.alpaca.markets/v1beta1/options/snapshots/{}"
STOCK_SNAPSHOTS = "https://data.alpaca.markets/v2/stocks/snapshots"
CLOCK = "https://paper-api.alpaca.markets/v2/clock"
FALLBACK = ["AAPL", "AMD", "AMZN", "AVGO", "COST", "DIA", "GOOGL", "IWM", "JPM", "META", "MSFT", "NFLX", "NVDA",
            "ORCL", "QQQ", "SPY", "TSLA", "XLE", "XLF", "XLI", "XLK", "XLV", "XLY"]
SLOTS = {"open": (dt.time(9, 30), dt.time(11, 0)), "mid": (dt.time(12, 0), dt.time(14, 0)),
         "close": (dt.time(15, 30), dt.time(16, 0))}
MAX_DAYS = 60
STRIKE_BAND = 0.10
COLUMNS = ["snapshot_at", "slot", "underlying", "spot", "spot_bid", "spot_ask", "option", "expiry", "type",
           "strike", "bid", "ask", "bid_size", "ask_size", "quote_time", "last", "last_size", "last_time", "iv",
           "delta", "day_volume"]
OCC = re.compile(r"^(?P<root>[A-Z.]+)(?P<ymd>\d{6})(?P<cp>[CP])(?P<k>\d{8})$")


def names() -> list[str]:
    try:
        syms = json.loads((ROOT / "scores" / "champion.json").read_text()).get("train_symbols") or []
    except (OSError, ValueError):
        syms = []
    return sorted(set(syms)) or FALLBACK


def slot_for(now_ny: dt.datetime) -> str | None:
    """Which slot a New York time falls in, if any."""
    t = now_ny.time()
    for name, (lo, hi) in SLOTS.items():
        if lo <= t < hi:
            return name
    return None


def parse_occ(sym: str) -> dict | None:
    m = OCC.match(sym)
    if not m:
        return None
    exp = dt.datetime.strptime(m["ymd"], "%y%m%d").date()
    return {"expiry": exp, "type": "call" if m["cp"] == "C" else "put", "strike": int(m["k"]) / 1000}


def keep(contract: dict, spot: float, today: dt.date) -> bool:
    """Friday expiries within MAX_DAYS, strikes within STRIKE_BAND of the stock price."""
    days = (contract["expiry"] - today).days
    return (0 <= days <= MAX_DAYS and contract["expiry"].weekday() == 4
            and abs(contract["strike"] / spot - 1) <= STRIKE_BAND)


def rows_from(underlying: str, stock: dict, snaps: dict, now: dt.datetime, slot: str) -> list[dict]:
    """Flatten Alpaca's option snapshots into one row per contract we keep."""
    lq, lt = stock.get("latestQuote") or {}, stock.get("latestTrade") or {}
    spot = lt.get("p") or ((lq.get("bp", 0) + lq.get("ap", 0)) / 2 if lq.get("ap") else None)
    if not spot:
        return []
    today = now.astimezone(NY).date()
    out = []
    for occ, s in sorted(snaps.items()):
        c = parse_occ(occ)
        if not c or not keep(c, spot, today):
            continue
        q, tr, g = s.get("latestQuote") or {}, s.get("latestTrade") or {}, s.get("greeks") or {}
        out.append({
            "snapshot_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "slot": slot, "underlying": underlying,
            "spot": spot, "spot_bid": lq.get("bp"), "spot_ask": lq.get("ap"), "option": occ,
            "expiry": c["expiry"].isoformat(), "type": c["type"], "strike": c["strike"],
            "bid": q.get("bp"), "ask": q.get("ap"), "bid_size": q.get("bs"), "ask_size": q.get("as"),
            "quote_time": q.get("t"), "last": tr.get("p"), "last_size": tr.get("s"), "last_time": tr.get("t"),
            "iv": s.get("impliedVolatility"), "delta": g.get("delta"),
            "day_volume": (s.get("dailyBar") or {}).get("v"),
        })
    return out


def spread_pct(r: dict) -> float | None:
    """(ask - bid) / mid, the cost of a round trip at the quotes; None without a two-sided quote."""
    b, a = r.get("bid"), r.get("ask")
    if not b or not a or a < b:
        return None
    return (a - b) / ((a + b) / 2)


def summary(rows: list[dict], day: str, slot: str) -> str:
    """Counts and median spreads per name: no prices, so it can be public."""
    lines = [f"## {day} {slot}", "", "| Name | Contracts | With bid and ask | Median spread (% of price) |",
             "| --- | --- | --- | --- |"]
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["underlying"], []).append(r)
    for name in sorted(by):
        sp = [x for x in (spread_pct(r) for r in by[name]) if x is not None]
        med = f"{statistics.median(sp) * 100:.1f}%" if sp else "-"
        lines.append(f"| {name} | {len(by[name])} | {len(sp)} | {med} |")
    return "\n".join(lines) + "\n"


class Alpaca:
    def __init__(self):
        import requests
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": os.environ.get("ALPACA_API_KEY", ""),
                               "APCA-API-SECRET-KEY": os.environ.get("ALPACA_SECRET_KEY", "")})

    def get(self, url: str, params: dict | None = None) -> dict:
        for attempt in range(6):
            r = self.s.get(url, params=params or {}, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(10 * (attempt + 1))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            return r.json()
        raise RuntimeError(f"HTTP {r.status_code} after retries")

    def market_open(self) -> bool:
        return bool(self.get(CLOCK).get("is_open"))

    def stocks(self, syms: list[str]) -> dict:
        return self.get(STOCK_SNAPSHOTS, {"symbols": ",".join(syms), "feed": "iex"})

    def chain(self, underlying: str, spot: float, today: dt.date) -> dict:
        out, token = {}, None
        while True:
            p = {"feed": "indicative", "limit": 1000,
                 "expiration_date_gte": today.isoformat(),
                 "expiration_date_lte": (today + dt.timedelta(days=MAX_DAYS)).isoformat(),
                 "strike_price_gte": round(spot * (1 - STRIKE_BAND), 2),
                 "strike_price_lte": round(spot * (1 + STRIKE_BAND), 2)}
            if token:
                p["page_token"] = token
            body = self.get(OPT_SNAPSHOTS.format(underlying), p)
            out.update(body.get("snapshots") or {})
            token = body.get("next_page_token")
            if not token:
                return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slot", choices=list(SLOTS), help="default: the slot New York time is in now")
    ap.add_argument("--force", action="store_true", help="save even if this slot is already saved today")
    args = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    now_ny = now.astimezone(NY)
    slot = args.slot or slot_for(now_ny)
    if not slot:
        print(f"{now_ny:%H:%M} New York time is outside the open, mid and close slots: nothing to save")
        return 0
    day = now_ny.date().isoformat()
    name = f"{day}_{slot}.csv.gz"
    if (VENDOR / f"{name}.enc").exists() and not args.force:
        print(f"{name} is already saved: nothing to do")
        return 0
    al = Alpaca()
    if not al.market_open():
        print("the US market is closed: nothing to save")
        return 0
    syms = names()
    stocks = al.stocks(syms)
    rows: list[dict] = []
    for u in syms:
        st = stocks.get(u) or {}
        spot = (st.get("latestTrade") or {}).get("p")
        if not spot:
            print(f"::warning::{u}: no stock price, skipped")
            continue
        try:
            snaps = al.chain(u, spot, now_ny.date())
        except RuntimeError as e:
            print(f"::warning::{u}: option snapshots failed ({e})")
            continue
        got = rows_from(u, st, snaps, now, slot)
        rows += got
        print(f"{u}: {len(got)} contracts")
    if not rows:
        print("::error::no option quotes saved")
        return 1
    PLAIN.mkdir(parents=True, exist_ok=True)
    with gzip.open(PLAIN / name, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    head = ("# Option spreads (bid/ask) for our names\n\nSaved three times a US trading day (open, mid-day, close) "
            "by research/chain_snapshot.py. The spread is (ask - bid) / middle price: what a round trip costs at "
            "the quotes. Prices themselves are kept encrypted in data/vendor/option_chains/.\n\n")
    old = SUMMARY.read_text() if SUMMARY.exists() else head
    body = old[len(head):] if old.startswith(head) else ""
    SUMMARY.write_text(head + summary(rows, day, slot) + "\n" + body)
    print(f"saved {len(rows)} contracts for {len({r['underlying'] for r in rows})} names to {PLAIN / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
