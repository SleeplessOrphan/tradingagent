"""Research: do Congress members' published trades give the champion an edge? (aim A2)

Reads the table saved by research/politician_trades.py and only counts a trade from its PUBLISHED date (through
`politician_trades.known_by`), because members can publish weeks after trading. Over the last 30 days of
publications on a ticker: more buys than sells skips the champion's new puts there, more sells than buys skips its
new calls. Judged by the with-and-without test of research/signal_test.py:

    python -m research.politician_signal --source synthetic --years 1
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from agent.config import WATCHLIST
from agent.overlays import Overlay
from research import politician_trades, signal_test

OUT_DIR = signal_test.OUT_DIR
INPUT = OUT_DIR / "politician_trades.csv"
NAME = "politician_signal"
WINDOW_DAYS = 30          # the publication day and the 29 calendar days after it
FIRST_DAY = pd.Timestamp("2024-01-01")   # real option prices start in January 2024
MIN_TRADES = 5            # fewer qualifying trades than this is too little to judge the signal


class PoliticianLean(Overlay):
    """Skip new trades that go against the side Congress members have recently been publishing."""
    only_extra = False

    def __init__(self, table: pd.DataFrame):
        t = table.copy()   # never touch the caller's table
        t["ticker"] = t["ticker"].astype(str).str.upper()
        t["side"] = t["side"].astype(str).str.lower()
        t["published_date"] = pd.to_datetime(t["published_date"], errors="coerce").dt.normalize()
        t = t.dropna(subset=["published_date"])
        self.by_ticker = {k: g for k, g in t.groupby("ticker")}

    def adjust(self, i, day, fc):
        rows = self.by_ticker.get(str(fc.symbol).upper())
        if rows is None:
            return fc
        today = pd.Timestamp(day).normalize()
        public = politician_trades.known_by(rows, today)    # only trades already published by today
        recent = public[public["published_date"] > today - pd.Timedelta(days=WINDOW_DAYS)]
        buys, sells = int((recent["side"] == "buy").sum()), int((recent["side"] == "sell").sum())
        if buys > sells and fc.p_up < 0.5:
            return None
        if sells > buys and fc.p_up > 0.5:
            return None
        return fc


def qualifying(table: pd.DataFrame) -> pd.DataFrame:
    """Trades for our 5 trading tickers published from 1 January 2024 on."""
    tick = table["ticker"].astype(str).str.upper().isin(WATCHLIST)
    published = pd.to_datetime(table["published_date"], errors="coerce") >= FIRST_DAY
    return table[tick & published]


def typical_delay(table: pd.DataFrame) -> float | None:
    """Median days between trade and publication, or None with no usable rows."""
    d = (pd.to_datetime(table["published_date"], errors="coerce")
         - pd.to_datetime(table["trade_date"], errors="coerce")).dt.days.dropna()
    return None if d.empty else float(d.median())


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _days(x: float) -> str:
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.1f}"


_PLAIN = {"keep": "the rule helped, so it is worth keeping",
          "drop": "the rule did not help, so it should be dropped",
          "needs more data": "there is not enough evidence yet to decide either way"}
TITLE = "# Do Congress members' published trades help the champion?"


def build_report(res: dict, n_trades: int, delay: float | None) -> str:
    rows = res["rows"]
    verdict, reason = res["verdict"], res["reason"]
    changed = sum(int(r.get("trades_changed") or 0) for r in rows)
    if delay is None:
        delay_line = "There were no trades to measure the delay between trade and publication."
    else:
        delay_line = (f"The typical delay between trade and publication was {_days(delay)} days (the median), "
                      "and a trade only counts from its published date.")
    out = [TITLE, "",
           "This study tests a simple rule: when members of Congress have published more buys than sells of a stock "
           "in the last 30 days, the champion skips new bets that it will fall (puts), and with more sells than buys "
           "it skips new bets that it will rise (calls). "
           f"Trading with and without the rule from the 5 start dates, {_PLAIN[verdict]}.", "",
           f"There were {n_trades} published trades for our 5 trading tickers since January 2024.", "",
           delay_line, "",
           f"**Verdict: {verdict}.** {reason}", "",
           f"The signal changed {changed} trades in total across the 5 start dates.", "",
           "| Start date | Return without | Return with | Trades without | Trades with | Trades changed | "
           "Real-priced with |", "|" + " --- |" * 7]
    for r in rows:
        out.append(f"| {r['start']} | {_pct(r['plain_return'])} | {_pct(r['signal_return'])} | {r['plain_trades']} | "
                   f"{r['signal_trades']} | {r['trades_changed']} | {_pct(r.get('signal_real_share'))} |")
    out += ["", "## What this means", "",
            "Trades are counted, not dollars, and equal buys and sells change nothing. A rule is kept only if it wins "
            "from at least 3 of the 5 start dates, its average return is higher, and every run priced at least 90% of "
            f"its trades from real option prices. With fewer than {MIN_TRADES} published trades for our tickers the "
            "answer is always needs more data."]
    return "\n".join(out) + "\n"


MISSING = (f"{TITLE}\n\n"
           "The Congress trades table (research/results/politician_trades.csv) is not there yet. "
           "The loader must run first: `python -m research.politician_trades`. Then run this study again.\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test following the side of Congress members' published trades")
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
    q = qualifying(table)
    n_trades = len(q)
    delay = typical_delay(q if n_trades else table)
    # signal_test.compare is looked up at call time; each run gets a fresh overlay
    out = OUT_DIR / f"{NAME}.json"
    res = signal_test.compare(lambda: PoliticianLean(table), NAME, source=a.source, years=a.years, out=out)
    if n_trades < MIN_TRADES:   # too few trades overrules whatever the with-and-without test said
        res = {**res, "verdict": "needs more data",
               "reason": f"There were only {n_trades} published trades for our tickers (at least {MIN_TRADES} are "
                         "needed), so the with-and-without numbers below cannot be trusted yet."}
        out.write_text(json.dumps(res, indent=1, default=str))
    report.write_text(build_report(res, n_trades, delay))   # replaces the generic .md compare wrote beside the .json
    print(f"{n_trades} published trades;", res["verdict"], "-", res["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
