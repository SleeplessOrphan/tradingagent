"""Research: does pausing new trades just before, and on, Fed / inflation / jobs days help? (aim A2)

The dates are published long ahead and already stored in agent.events, so using them never peeks into the future.
Three variants run through the with-and-without test of research/signal_test.py:

    python -m research.fed_days --source synthetic --years 1
"""
from __future__ import annotations

import argparse

import numpy as np

from agent import events
from agent.overlays import Overlay
from research import signal_test

OUT_DIR = signal_test.OUT_DIR
VARIANTS = {
    "fed_days_fed_only": ("fomc",),
    "fed_days_inflation_and_jobs": ("cpi", "jobs"),
    "fed_days_all_three": ("fomc", "cpi", "jobs"),
}
LABELS = {"fed_days_fed_only": "Fed days only",
          "fed_days_inflation_and_jobs": "inflation and jobs days only",
          "fed_days_all_three": "all three together"}


class EventPause(Overlay):
    """Skip the champion's new trades on an event day and on the trading day before it."""
    only_extra = False

    def __init__(self, kinds=("fomc", "cpi", "jobs")):
        self.kinds = tuple(kinds)
        hol = events.holidays()
        dates = events.macro_dates()
        blocked = set()
        for k in self.kinds:
            for e in dates[k]:
                blocked.add(e)
                # busday_offset skips weekends and market holidays, so a Monday event blocks the Friday before.
                blocked.add(np.busday_offset(e, -1, roll="backward", holidays=hol))
        self.blocked = blocked

    def adjust(self, i, day, fc):
        d = np.datetime64(day.date() if hasattr(day, "date") else day, "D")
        return None if d in self.blocked else fc


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _gain(r: dict) -> float:
    return sum(x["signal_return"] - x["plain_return"] for x in r["rows"]) / len(r["rows"])


def build_report(results: dict) -> str:
    best = max(results, key=lambda k: _gain(results[k]))
    b = results[best]
    out = ["# Does pausing before Fed, inflation and jobs days help?", "",
           f"The best variant was {LABELS[best]}, and its verdict is {b['verdict']}. "
           f"It changed the average return by {_gain(b) * 100:+.1f} percentage points compared with the plain champion.", "",
           "## What these days are", "",
           "- **Fed day:** the day the US central bank (the Federal Reserve) announces whether interest rates go up, "
           "down or stay put. Markets often jump when the news comes out.",
           "- **CPI release:** the monthly report on inflation, meaning how fast everyday prices are rising. "
           "A surprise can move shares quickly.",
           "- **Jobs report:** the monthly count of new jobs and the unemployment rate (also called payrolls). "
           "It is one of the most watched numbers in the market.", "",
           "The idea tested: skip opening new trades on each of these days and on the trading day before, "
           "because the jumps can hurt a trade. The dates are published a year ahead, so this uses no future knowledge.", ""]
    for name, r in results.items():
        out += [f"## {LABELS[name]}: {r['verdict']}", "", r["reason"], "",
                "| Start date | Return without | Return with | Trades changed | Real-priced with |", "|" + " --- |" * 5]
        for x in r["rows"]:
            out.append(f"| {x['start']} | {_pct(x['plain_return'])} | {_pct(x['signal_return'])} | "
                       f"{x['trades_changed']} | {_pct(x['signal_real_share'])} |")
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test pausing new trades around Fed, inflation and jobs days")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    results = {}
    for name, kinds in VARIANTS.items():
        # signal_test.compare is looked up at call time; each run gets a fresh overlay
        results[name] = signal_test.compare(lambda k=kinds: EventPause(k), name, a.source, a.years,
                                            out=OUT_DIR / f"{name}.json")
    (OUT_DIR / "fed_days.md").write_text(build_report(results))
    for name, r in results.items():
        print(name, r["verdict"], "-", r["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
