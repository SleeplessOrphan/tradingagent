"""Research: the Wikipedia page-view rule at 1.5 times, from all 21 start days and over the last 6 months (aim A3).

The 1.5x rule gave the biggest gain of any signal from 5 start dates. This runs the same harder check as
research/attention_wide.py (which does all the work; only the level is different) and ends the report by
comparing it with the saved 2x result.

    python -m research.attention_wide_15 --source synthetic --years 3.5 --first 2024-01-02 --last 2024-01-04
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research import attention_wide as aw
from research import signal_test as st
from research.attention_signal import INPUT, AttentionPause  # noqa: F401  (re-exported on purpose)
from research.attention_wide import _is_estimated, decide_wide  # noqa: F401
from research.multi_start_wide import FIRST, LAST, start_days  # noqa: F401

OUT = st.OUT_DIR / "attention_wide_1.5x.json"
THRESHOLD = 1.5
TITLE = "# The Wikipedia page-view rule at 1.5 times, from every start day and over the last 6 months"
LEVEL = " at 1.5 times the usual views"


def _summary(data: dict) -> tuple[int, int, float | None]:
    counted = [r for r in data["rows"] if not r.get("estimated")]
    wins = sum(1 for r in counted if r["signal_return"] > r["plain_return"])
    return wins, len(counted), (data.get("last6") or {}).get("signal_return")


def comparison_line(new: dict) -> str:
    """One line comparing this run with the saved 2x result; says so plainly when that is missing or unreadable."""
    try:
        ow, oc, o6 = _summary(json.loads(aw.OUT.read_text()))
    except FileNotFoundError:
        return "No saved 2x result was found yet, so there is nothing to compare 1.5x with."
    except (ValueError, KeyError, TypeError, OSError):
        return "The saved 2x result could not be read, so 1.5x cannot be compared with it."
    nw, nc, n6 = _summary(new)
    return (f"Compared with 2x: the 2x rule won from {ow} of {oc} counted start days and returned {aw._pct(o6)} over "
            f"the last 6 months; the 1.5x rule won from {nw} of {nc} and returned {aw._pct(n6)}.")


def run(source: str, years: float | None, first: str, last: str, out: Path) -> dict:
    data = aw.run(source, years, first, last, out, THRESHOLD, TITLE, LEVEL)
    report = out.with_suffix(".md")
    report.write_text(report.read_text().rstrip("\n") + "\n\n" + comparison_line(data) + "\n")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Page-view rule at 1.5 times from every start day and over the last 6 months")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--first", default=FIRST)
    ap.add_argument("--last", default=LAST)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if not INPUT.exists():
        a.out.parent.mkdir(parents=True, exist_ok=True)
        msg = (f"{TITLE}\n\nThe page-views table ({INPUT.name}) is not there yet. Run "
               "`python -m research.crowd_attention` first, then run this study again.\n")
        a.out.with_suffix(".md").write_text(msg)
        print(msg.splitlines()[-1])
        return 0
    res = run(a.source, a.years, a.first, a.last, a.out)
    print(res["verdict"], "-", res["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
