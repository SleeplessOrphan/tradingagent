"""Research: does pausing a stock's new trades around its own earnings report help? (aim A2)

Dates come from agent.events.earnings_dates (announced weeks ahead, so no peeking), fetched once up front.
Two variants run through the with-and-without test of research/signal_test.py:

    python -m research.earnings_days --source synthetic --years 1
"""
from __future__ import annotations

import argparse

import numpy as np

from agent import events
from agent.config import WATCHLIST
from agent.events import EARNINGS_VISIBLE_DAYS, earnings_dates   # tests replace these names on this module
from agent.overlays import Overlay
from research import signal_test
from research.multi_start import START_DATES

OUT_DIR = signal_test.OUT_DIR
FUNDS = ("SPY", "QQQ")
# variant -> (trading days before the report where pausing starts, trading days after where it ends)
WINDOWS = {1: (1, 0), 2: (3, 1)}
NAMES = {1: "earnings_days_v1_day_before_and_day_of", 2: "earnings_days_v2_three_before_one_after"}
RULES = {1: "Skip new trades on the day before the report and on the day of the report.",
         2: "Skip new trades from 3 trading days before the report until 1 trading day after it."}
RANK = {"keep": 2, "needs more data": 1, "drop": 0}


class EarningsPause(Overlay):
    """Skip the champion's new trades on a stock around that stock's own report; funds and open trades are left alone."""
    only_extra = False

    def __init__(self, dates: dict, variant: int):
        self.before, self.after = WINDOWS[variant]
        self.hol = events.holidays()
        self.dates = {}
        for sym, ds in dates.items():
            arr = np.unique(np.array(list(ds), dtype="datetime64[D]"))
            if sym not in FUNDS and len(arr):
                self.dates[sym] = arr

    def adjust(self, i, day, fc):
        arr = self.dates.get(fc.symbol)
        if arr is None:
            return fc
        d = np.datetime64(day.date() if hasattr(day, "date") else day, "D")
        # trading days from today to each report: 0 = report day, positive = report still ahead, negative = past
        k = np.busday_count(d, arr, holidays=self.hol)
        # A report is known only within the visibility window; past reports are always known (read at call time).
        known = k <= EARNINGS_VISIBLE_DAYS
        hit = known & (k <= self.before) & (k >= -self.after)
        return None if hit.any() else fc


def load_dates() -> dict:
    """One call per stock, in the parent process. A failed download just means that stock has no dates."""
    found = {}
    for sym in WATCHLIST:
        if sym in FUNDS:
            continue
        try:
            found[sym] = np.asarray(earnings_dates(sym), dtype="datetime64[D]")
        except Exception:
            found[sym] = np.array([], dtype="datetime64[D]")
    return found


def write_dates(dates: dict) -> None:
    rows = sorted({(s, str(d)) for s, arr in dates.items() for d in arr if str(d) >= "2024-01-01"})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "earnings_days_dates.csv").write_text("ticker,date\n" + "".join(f"{s},{d}\n" for s, d in rows))


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _gain(r: dict) -> float:
    return sum(x["signal_return"] - x["plain_return"] for x in r["rows"]) / len(r["rows"])


def build_report(results: dict | None) -> str:
    """results: variant -> compare() result, or None when no earnings dates could be loaded."""
    out = ["# Does pausing around a stock's earnings report help?", ""]
    if results is None:
        out += ["There are no earnings dates to test with, so nothing was run. "
                "The verdict for both variants is needs more data.", ""]
    else:
        best = max(results, key=lambda v: (RANK[results[v]["verdict"]], _gain(results[v])))
        b = results[best]
        out += [f"The best idea was variant {best}, and its verdict is {b['verdict']}. "
                f"It changed the average return by {_gain(b) * 100:+.1f} percentage points compared with the plain champion.", ""]
    out += ["An earnings report is a company's results for the last three months (a quarter), and a stock can jump or "
            "drop a lot the moment the numbers come out, because they are often better or worse than people expected.", ""]
    for v in (1, 2):
        out += [f"## Variant {v}", "", RULES[v], ""]
        if results is None:
            out += ["No earnings dates could be loaded.", "", "Verdict: needs more data", ""]
            continue
        r = results[v]
        out += [f"Verdict: {r['verdict']}", "", r["reason"], "",
                "| Start date | Return without | Return with | Trades changed | Real-priced with |", "|" + " --- |" * 5]
        out += [f"| {x['start']} | {_pct(x['plain_return'])} | {_pct(x['signal_return'])} | "
                f"{x['trades_changed']} | {_pct(x['signal_real_share'])} |" for x in r["rows"]]
        out.append("")
        if any(x["start"] != s for x, s in zip(r["rows"], START_DATES)):
            # a short run cannot begin on the planned day, so show which day each run really began on
            out += ["| Planned start date | First day traded |", "| --- | --- |"]
            out += [f"| {s} | {x['start']} |" for x, s in zip(r["rows"], START_DATES)]
            out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test pausing new trades around each stock's earnings report")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    dates = load_dates()
    write_dates(dates)
    if not any(len(v) for v in dates.values()):
        print("No earnings dates could be loaded, so nothing was tested (needs more data).")
        (OUT_DIR / "earnings_days.md").write_text(build_report(None))
        return 0
    results = {}
    for v in (1, 2):
        # looked up at call time; each run gets a fresh overlay because they keep state between days
        results[v] = signal_test.compare(lambda v=v: EarningsPause(dates, v), NAMES[v], source=a.source,
                                         years=a.years, out=OUT_DIR / f"{NAMES[v]}.json")
    (OUT_DIR / "earnings_days.md").write_text(build_report(results))
    for v, r in results.items():
        print(f"variant {v}", r["verdict"], "-", r["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
