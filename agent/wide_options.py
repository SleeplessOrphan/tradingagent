"""Research only: download a WIDE pool of real option prices for later studies (branch wide-option-data).

Kirsten (29 Nov 2026): "get as much data as could be helpful in the future ... the wider pool of options as well
as the different methods of options". So, for each name below and every month from Jan 2024 (Alpaca's free option
history starts then), this saves the daily bars of:
  - calls AND puts (so put-buying and credit spreads can be priced, not only the calls v9 buys)
  - a ladder of strikes around the price (both legs of any spread, and in/at/out of the money)
  - the two nearest standard monthly expiries 2-11 weeks out (the hold lengths our versions use)
Only free Alpaca endpoints are used (option contracts incl. expired, daily option bars, daily stock bars).
Nothing here trades or changes how anything is scored.

Saved (gzipped, committed on the research branch): data/wide_options/
  bars_<SYM>.csv.gz       every daily option bar: occ,date,o,h,l,c,v,vw,n
  contracts_<SYM>.json.gz the listed contracts found each month
  spot_<SYM>.csv.gz       the stock's daily raw (unadjusted) close, from Alpaca, to place strikes
  summary.json            counts per name, API calls, errors
Run (names already saved are skipped): python -m agent.wide_options [--symbols SPY,QQQ] [--start 2024-01-01] [--strikes 25] [--width 0.15]
Needs ALPACA_API_KEY / ALPACA_SECRET_KEY (repo secrets; the workflow wide-option-data.yml passes them).
"""
from __future__ import annotations

import argparse
import gzip
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .config import ROOT
from .real_options import BAR_FIELDS, AlpacaOptions, _bar_date

OUT = ROOT / "data" / "wide_options"
STOCKS = "https://data.alpaca.markets/v2/stocks/bars"
# v9's names, then the most liquid option names from the liquidity check (agent/liquidity.py, 29 Nov 2026)
SYMBOLS = ("SPY", "QQQ", "AAPL", "MSFT", "NVDA", "IWM", "META", "TSLA", "AMZN", "GOOGL", "AMD", "AVGO", "ORCL",
           "NFLX", "DIA")


def third_friday(y: int, m: int) -> date:
    d = date(y, m, 15)
    return d + timedelta(days=(4 - d.weekday()) % 7)


def monthly_expiries(start: date, lo_days: int = 14, hi_days: int = 77, n: int = 2) -> list[date]:
    """The next `n` standard monthly expiries (third Friday) between lo_days and hi_days after `start`."""
    out, y, m = [], start.year, start.month
    for _ in range(5):
        e = third_friday(y, m)
        if lo_days <= (e - start).days <= hi_days:
            out.append(e)
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return out[:n]


def ladder(listed: list[dict], spot: float, width: float, per_side: int) -> list[dict]:
    """Up to `per_side` strikes below and above the price, within +-width, evenly spread (always incl. nearest)."""
    lo = sorted((c for c in listed if spot * (1 - width) <= c["strike"] <= spot), key=lambda c: -c["strike"])
    hi = sorted((c for c in listed if spot < c["strike"] <= spot * (1 + width)), key=lambda c: c["strike"])

    def pick(xs):
        if len(xs) <= per_side:
            return xs
        step = len(xs) / per_side
        return [xs[int(i * step)] for i in range(per_side)]
    return pick(lo) + pick(hi)


def spot_closes(client: AlpacaOptions, symbol: str, start: str, end: str) -> pd.Series:
    rows, token = [], None
    while True:
        p = {"symbols": symbol, "timeframe": "1Day", "start": start, "end": end, "limit": 10000,
             "adjustment": "raw", "feed": "iex"}
        if token:
            p["page_token"] = token
        body = client._get(STOCKS, p)
        rows += (body.get("bars") or {}).get(symbol, [])
        token = body.get("next_page_token")
        if not token:
            break
    return pd.Series({_bar_date(b["t"]): float(b["c"]) for b in rows}, dtype=float).sort_index()


def harvest(symbol: str, client: AlpacaOptions, start: date, end: date, per_side: int, width: float) -> dict:
    spot = spot_closes(client, symbol, start.isoformat(), end.isoformat())
    if spot.empty:
        return {"symbol": symbol, "error": "no stock bars"}
    chosen: dict[str, dict] = {}
    month_rows = []
    m = date(start.year, start.month, 1)
    while m <= end:
        s = spot[spot.index >= m.isoformat()]
        if s.empty:
            break
        px, day0 = float(s.iloc[0]), s.index[0]
        for exp in monthly_expiries(m):
            for kind in ("call", "put"):
                listed = [c for c in client.contracts(symbol, kind, (exp - timedelta(days=1)).isoformat(), exp.isoformat(),
                                                      px * (1 - width), px * (1 + width))]
                for c in ladder(listed, px, width, per_side):
                    chosen.setdefault(c["symbol"], {**c, "kind": kind, "first_month": m.isoformat()})
                month_rows.append({"month": m.isoformat(), "day": day0, "spot": px, "expiry": exp.isoformat(),
                                   "kind": kind, "listed": len(listed)})
        m = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    bars, errors = [], []
    by_first: dict[str, list[str]] = {}
    for occ, c in chosen.items():
        by_first.setdefault(c["first_month"], []).append(occ)
    for first, occs in sorted(by_first.items()):
        lo = (date.fromisoformat(first) - timedelta(days=10)).isoformat()
        hi = min(end, max(date.fromisoformat(chosen[o]["expiry"]) for o in occs)).isoformat()
        try:
            got = client.bars(occs, lo, hi)
        except Exception as exc:  # noqa: BLE001 - e.g. the free plan refuses the latest weeks (HTTP 403)
            errors.append(f"{first}: {exc!r}"[:200])
            continue
        for occ, rows in got.items():
            bars += [{"occ": occ, "date": _bar_date(b["t"]), **{k: b.get(k) for k in BAR_FIELDS}} for b in rows]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(bars, columns=["occ", "date", *BAR_FIELDS]).to_csv(OUT / f"bars_{symbol}.csv.gz", index=False)
    with gzip.open(OUT / f"contracts_{symbol}.json.gz", "wt") as f:
        json.dump({"contracts": list(chosen.values()), "months": month_rows}, f)
    spot.rename("close").rename_axis("date").to_csv(OUT / f"spot_{symbol}.csv.gz")
    return {"symbol": symbol, "contracts": len(chosen), "with_bars": len({b["occ"] for b in bars}), "bars": len(bars),
            "calls": sum(c["kind"] == "call" for c in chosen.values()), "puts": sum(c["kind"] == "put" for c in chosen.values()), "bar_errors": errors[:10]}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--strikes", type=int, default=25, help="strikes kept on each side of the price")
    ap.add_argument("--width", type=float, default=0.15, help="strikes within this share of the price")
    ap.add_argument("--redo", action="store_true", help="download names that are already saved again")
    a = ap.parse_args(argv)
    client = AlpacaOptions(pause=0.6)   # half the free limit: the Alpaca key is shared with other research jobs
    end = date.today() - timedelta(days=35)   # the free plan refuses roughly the last month of option bars
    out = {"start": a.start, "end": end.isoformat(), "strikes_per_side": a.strikes, "width": a.width, "names": [],
           "errors": []}
    for sym in [s.strip().upper() for s in a.symbols.split(",") if s.strip()]:
        if (OUT / f"bars_{sym}.csv.gz").exists() and not a.redo:   # already downloaded by an earlier run
            out["names"].append({"symbol": sym, "skipped": "already downloaded"})
            continue
        try:
            r = harvest(sym, client, date.fromisoformat(a.start), end, a.strikes, a.width)
        except Exception as exc:  # noqa: BLE001 - one name failing must not lose the others
            r = {"symbol": sym, "error": repr(exc)[:300]}
            out["errors"].append(r)
        out["names"].append(r)
        print(json.dumps(r), flush=True)
    out["api_calls"] = client.calls
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
