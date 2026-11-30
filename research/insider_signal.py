"""Research: does skipping put trades after company insiders bought their own stock help the champion? (aim A2)

Reads the purchase table saved by research/insider_buys.py and only counts a purchase from its FILING date (through
`insider_buys.known_by`), because filings can arrive weeks after the trade. The overlay runs through the
with-and-without test of research/signal_test.py:

    python -m research.insider_signal --source synthetic --years 1
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from agent.config import WATCHLIST
from agent.overlays import Overlay
from research import insider_buys, signal_test

OUT_DIR = signal_test.OUT_DIR
INPUT = OUT_DIR / "insider_buys.csv"
NAME = "insider_signal"
WINDOW_DAYS = 30          # a purchase blocks puts on the filing day and the 29 calendar days after it
FIRST_DAY = pd.Timestamp("2024-01-01")   # real option prices start in January 2024
MIN_PURCHASES = 5         # fewer qualifying purchases than this is too little to judge the signal


class InsiderBuySkipPuts(Overlay):
    """Skip a new bearish (put) trade on a stock whose insiders' purchase was filed in the last 30 days."""
    only_extra = False

    def __init__(self, table: pd.DataFrame):
        t = table.copy()   # never touch the caller's table
        t["ticker"] = t["ticker"].astype(str).str.upper()
        t["filing_date"] = pd.to_datetime(t["filing_date"]).dt.normalize()
        self.by_ticker = {k: g for k, g in t.groupby("ticker")}

    def adjust(self, i, day, fc):
        if fc.p_up >= 0.5:      # bullish: a call, insiders buying agrees with it
            return fc
        rows = self.by_ticker.get(str(fc.symbol).upper())
        if rows is None:
            return fc
        today = pd.Timestamp(day).normalize()
        public = insider_buys.known_by(rows, today)    # only purchases already filed by today
        recent = public["filing_date"] > today - pd.Timedelta(days=WINDOW_DAYS)
        return None if recent.any() else fc


def qualifying(table: pd.DataFrame) -> int:
    """Purchases for our 5 trading tickers filed from 1 January 2024 on."""
    tick = table["ticker"].astype(str).str.upper().isin(WATCHLIST)
    filed = pd.to_datetime(table["filing_date"]) >= FIRST_DAY
    return int((tick & filed).sum())


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


_PLAIN = {"keep": "the rule helped, so it is worth keeping",
          "drop": "the rule did not help, so it should be dropped",
          "needs more data": "there is not enough evidence yet to decide either way"}


def build_report(res: dict, n_buys: int) -> str:
    rows = res["rows"]
    verdict, reason = res["verdict"], res["reason"]
    changed = sum(int(r.get("trades_changed") or 0) for r in rows)
    out = ["# Does company insider buying help the champion?", "",
           "This study tests a simple rule: when a company's own insiders have publicly reported buying its shares in "
           "the last 30 days, the champion skips new bets that the stock will fall (put trades). "
           f"Trading with and without the rule from the 5 start dates, {_PLAIN[verdict]}.", "",
           f"There were {n_buys} qualifying insider purchases for our 5 trading tickers, filed since January 2024 "
           "(a purchase only counts from its filing date, the day it became public).", "",
           f"**Verdict: {verdict}.** {reason}", "",
           f"The signal changed {changed} trades in total across the 5 start dates.", "",
           "| Start date | Return without | Return with | Trades without | Trades with | Trades changed | "
           "Real-priced with |", "|" + " --- |" * 7]
    for r in rows:
        out.append(f"| {r['start']} | {_pct(r['plain_return'])} | {_pct(r['signal_return'])} | {r['plain_trades']} | "
                   f"{r['signal_trades']} | {r['trades_changed']} | {_pct(r.get('signal_real_share'))} |")
    out += ["", "## What this means", "",
            "Calls (bets that the stock will rise) are never touched. A rule is kept only if it wins from at least 3 "
            "of the 5 start dates, its average return is higher, and every run priced at least 90% of its trades "
            f"from real option prices. With fewer than {MIN_PURCHASES} qualifying purchases the answer is always "
            "needs more data."]
    return "\n".join(out) + "\n"


MISSING = ("# Does company insider buying help the champion?\n\n"
           "The insider purchase table (research/results/insider_buys.csv) is not there yet. "
           "The loader must run first: `python -m research.insider_buys`. Then run this study again.\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test skipping put trades after company insiders bought their stock")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = OUT_DIR / f"{NAME}.md"
    if not INPUT.exists():
        report.write_text(MISSING)
        print(MISSING.splitlines()[-1])
        return 0
    table = pd.read_csv(INPUT)
    n_buys = qualifying(table)
    # signal_test.compare is looked up at call time; each run gets a fresh overlay
    out = OUT_DIR / f"{NAME}.json"
    res = signal_test.compare(lambda: InsiderBuySkipPuts(table), NAME, source=a.source, years=a.years, out=out)
    if n_buys < MIN_PURCHASES:   # too few purchases overrules whatever the with-and-without test said
        res = {**res, "verdict": "needs more data",
               "reason": f"There were only {n_buys} qualifying purchases (at least {MIN_PURCHASES} are needed), "
                         "so the with-and-without numbers below cannot be trusted yet."}
        out.write_text(json.dumps(res, indent=1, default=str))
    report.write_text(build_report(res, n_buys))   # replaces the generic .md compare wrote beside the .json
    print(f"{n_buys} qualifying purchases;", res["verdict"], "-", res["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
