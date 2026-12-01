"""Research: the three kept signal rules switched on together (aim A1).

Page-view pause at 2x, earnings pause (day before and day of) and chips announcement pause, joined with
agent.overlays.Chain and run through the usual with-and-without test from the 5 start dates. A rule whose input
file is missing is left out and the report says so. Nothing here is promoted or used by live trading.

    python -m research.stacked_signals [--source auto] [--years 1.5]
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from agent.overlays import Chain
from research import signal_test
from research.attention_signal import INPUT as ATTENTION_INPUT
from research.attention_signal import AttentionPause
from research.earnings_days import EarningsPause, load_dates
from research.policy_signal import INPUT as POLICY_INPUT
from research.policy_signal import PolicyPause

OUT_DIR = signal_test.OUT_DIR
NAME = "stacked_signals"
RULES = ("page views", "earnings", "chips")
# Each rule's own saved result (written by its own study), used for the side-by-side table.
OWN_FILES = {"page views": "attention_signal_2x.json",
             "earnings": "earnings_days_v1_day_before_and_day_of.json",
             "chips": "policy_signal_chips.json"}


def _has_rows(table) -> bool:
    return table is not None and len(table) > 0


def _has_dates(dates) -> bool:
    return bool(dates) and any(len(v) > 0 for v in dates.values())


def build_overlay(attention_table, dates, policy_table) -> tuple[Chain, list[str]]:
    """The combined overlay and the names of the rules in it (inputs that are missing leave their rule out)."""
    parts, used = [], []
    if _has_rows(attention_table):
        parts.append(AttentionPause(attention_table, 2.0))
        used.append("page views")
    if _has_dates(dates):
        parts.append(EarningsPause(dates, 1))
        used.append("earnings")
    if _has_rows(policy_table):
        parts.append(PolicyPause(policy_table, "chips"))
        used.append("chips")
    return Chain(*parts), used


def _read_csv(path) -> pd.DataFrame | None:
    try:
        if not path.exists():
            return None
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, OSError):
        return None


def _own_change(rule: str) -> float | None:
    """A rule's own average change in percentage points from its saved result, or None if not run yet."""
    try:
        rows = json.loads((OUT_DIR / OWN_FILES[rule]).read_text())["rows"]
        return sum(r["signal_return"] - r["plain_return"] for r in rows) / len(rows) * 100
    except (OSError, ValueError, KeyError, ZeroDivisionError, TypeError):
        return None


def _left_out_lines(used) -> list[str]:
    return [f"- Left out (no input to build it from): {r}." for r in RULES if r not in used]


def build_report(result: dict | None, used: list[str]) -> str:
    out = ["# Stacked signals: the three kept rules together", ""]
    if result is None:
        out += ["None of the three rules had its input file, so nothing was tested. Run the studies for page views, "
                "earnings and chips announcements first, then run this again.", ""]
        out += _left_out_lines(used)
        return "\n".join(out) + "\n"
    rows = result["rows"]
    n = len(rows)
    plain = sum(r["plain_return"] for r in rows) / n * 100
    comb = sum(r["signal_return"] for r in rows) / n * 100 - plain
    if comb > 0:
        out += [f"Switching the rules on together beat the plain champion, which averaged {plain:.1f}% across the 5 "
                f"start dates. On average it came out {comb:.1f} percentage points ahead.", ""]
    else:
        out += [f"Switching the rules on together did not beat the plain champion, which averaged {plain:.1f}% "
                f"across the 5 start dates. On average it finished {abs(comb):.1f} percentage points behind.", ""]
    out += [f"**Verdict: {result['verdict']}.** {result['reason']}", "",
            "Rules switched on: " + ", ".join(used) + "."]
    out += _left_out_lines(used)
    out += ["", "| Start date | Return without | Return with | S&P 500 |", "| --- | --- | --- | --- |"]
    for r in rows:
        out.append(f"| {r['start']} | {signal_test._pct(r['plain_return'])} | {signal_test._pct(r['signal_return'])} | "
                   f"{signal_test._pct(r.get('spy_return'))} |")
    out += ["", "| Rule | Average change on its own (points) |", "| --- | --- |"]
    own = {}
    for r in RULES:
        own[r] = _own_change(r)
        shown = "not run yet" if own[r] is None else format(own[r], ".1f")
        out.append(f"| {r} | {shown} |")
    out.append(f"| All rules together | {comb:.1f} |")
    known = [own[r] for r in used if own[r] is not None]
    out.append("")
    if not known:
        out.append("The single rules have no saved results yet, so we cannot say whether their gains add up.")
    elif comb < sum(known) - 0.05:
        out.append("The gains overlap: together they gained less than the single rules do added up, so they "
                   "were mostly helping on the same trades.")
    else:
        out.append("The gains add up: together they gained at least as much as the single rules do added up, "
                   "so they were helping on different trades.")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test the three kept signal rules switched on together")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    att, pol = _read_csv(ATTENTION_INPUT), _read_csv(POLICY_INPUT)
    dates = load_dates()
    _, used = build_overlay(att, dates, pol)
    report = OUT_DIR / f"{NAME}.md"
    if not used:
        report.write_text(build_report(None, used))
        print("No input files for any rule: nothing to test.")
        return 0

    def make():
        return build_overlay(att, dates, pol)[0]   # fresh each call: overlays keep state between days

    result = signal_test.compare(make, NAME, source=a.source, years=a.years, out=OUT_DIR / f"{NAME}.json")
    report.write_text(build_report(result, used))   # after compare, which writes its own .md of the same name
    print(result["verdict"], "-", result["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
