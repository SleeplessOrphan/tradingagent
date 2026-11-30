"""Research: does skipping the champion's riskiest trades when few big stocks are rising help? (aim A4)

"Breadth" (the `mk_breadth` column the backtest builds) is the share of big stocks above their 50-day average
price. Three variants of the with-and-without test in research/signal_test.py:
  1. skip new calls when breadth is below 40%   2. skip new puts when breadth is above 70%   3. both.

    python -m research.breadth_filter --source synthetic --years 1
"""
from __future__ import annotations

import argparse

import pandas as pd

from agent.overlays import Overlay
from research import signal_test

OUT_DIR = signal_test.OUT_DIR
LOW, HIGH = 0.40, 0.70


class BreadthFilter(Overlay):
    """Skip new calls on weak breadth and/or new puts on strong breadth; open trades are never touched."""
    only_extra = False

    def __init__(self, skip_calls_below: float | None = None, skip_puts_above: float | None = None):
        self.low, self.high = skip_calls_below, skip_puts_above
        self.by_day: dict = {}

    def setup(self, strategy, data) -> None:
        super().setup(strategy, data)
        self.by_day = {}
        if "mk_breadth" in data:
            for d, b in zip(pd.to_datetime(data["date"]), data["mk_breadth"]):
                if pd.notna(b):
                    self.by_day[d.normalize()] = float(b)

    def adjust(self, i, day, fc):
        # fc.date is the evening the forecast was made on, so that evening's breadth is known; `day` and later
        # days are never looked at.
        b = self.by_day.get(pd.Timestamp(fc.date).normalize())
        if b is None:
            return fc
        if self.low is not None and fc.p_up > 0.5 and b < self.low:
            return None
        if self.high is not None and fc.p_up < 0.5 and b > self.high:
            return None
        return fc


VARIANTS = [
    ("calls", "Skip new calls when breadth is below 40%", dict(skip_calls_below=LOW)),
    ("puts", "Skip new puts when breadth is above 70%", dict(skip_puts_above=HIGH)),
    ("both", "Skip new calls below 40% and new puts above 70%", dict(skip_calls_below=LOW, skip_puts_above=HIGH)),
]
MEASURE = "- **Measure:** breadth, the share of big stocks above their 50-day average price, at the evening's close.\n"
RULES = {
    "calls": MEASURE + "- **Threshold:** below 40%.\n"
             "- **When it trips:** the champion skips new calls the next morning; puts go ahead.",
    "puts": MEASURE + "- **Threshold:** above 70%.\n"
            "- **When it trips:** the champion skips new puts the next morning; calls go ahead.",
    "both": MEASURE + "- **Threshold:** below 40% for calls, above 70% for puts.\n"
            "- **When it trips:** the champion skips new calls on weak breadth and new puts on strong breadth.",
}


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _avg(r: dict) -> float:
    return sum(x["signal_return"] for x in r["rows"]) / len(r["rows"])


def build_report(results: dict) -> str:
    best = max(results, key=lambda k: _avg(results[k]))
    label = {k: t for k, t, _ in VARIANTS}
    out = ["# Does skipping the riskiest trades on weak or strong breadth help?", "",
           f"The best rule was \"{label[best].lower()}\", and its verdict is {results[best]['verdict']}. "
           f"It averaged {_pct(_avg(results[best]))} across the 5 start dates.", "",
           "Breadth is simply the share of big stocks trading above their average price of the last 50 days, so "
           "high means a broad rally and low means a weak market. Each rule looks only at that evening's breadth, "
           "and trades already open run as usual.", ""]
    for k, r in results.items():
        out += [f"## {label[k]}: verdict {r['verdict']}", "", RULES[k], "", r["reason"], "",
                "| Start date | Return without | Return with | Worst dip without | Worst dip with | Trades changed |",
                "|" + " --- |" * 6]
        for x in r["rows"]:
            out.append(f"| {x['start']} | {_pct(x['plain_return'])} | {_pct(x['signal_return'])} | "
                       f"{_pct(x.get('plain_dip'))} | {_pct(x.get('signal_dip'))} | {x.get('trades_changed')} |")
        out.append("")
    out.append("A rule is kept only if it wins from at least 3 of the 5 start dates, its average is higher, and every "
               "run priced at least 90% of its trades from real option prices. Research only; live trading is unchanged.")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test a breadth filter on the champion's new trades")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    results = {}
    for key, _, kw in VARIANTS:
        name = f"breadth_filter_{key}"
        results[key] = signal_test.compare(lambda kw=kw: BreadthFilter(**kw), name, source=a.source, years=a.years,
                                           out=OUT_DIR / f"{name}.json")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "breadth_filter.md").write_text(build_report(results))
    for k, r in results.items():
        print(k, r["verdict"], "-", r["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
