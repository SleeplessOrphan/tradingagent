"""How early do simple day-by-day warnings notice that a jumpy quarter has started, and how often do they cry wolf?

Quarter labels (agent.quarter_blocks.kind) are only known once a quarter is over; a switch has to act during it.
Each warning below uses only closes up to that evening, so nothing here looks ahead.
Run: python -m research.jumpy_warning
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agent import quarter_blocks as qb
from agent.regimes import quiet_flags

OUT_MD = Path(__file__).parent / "results" / "jumpy_warning.md"
OUT_JSON = Path(__file__).parent / "results" / "jumpy_warning.json"
WARNINGS = ("fast_moves", "slide", "not_quiet")
LABELS = {"fast_moves": "fast moves", "slide": "slide", "not_quiet": "not quiet"}
FIRST_REAL = 2024   # earlier quarters are shown for information only
FIRST_SHOWN = "2019Q1"
SLIDE_DAYS, SLIDE_DROP, VOL_DAYS = 60, 0.05, 20
MIN_DAYS = 10   # fewer trading days than this in a quarter is too little to label it


def warning_flags(close: pd.Series) -> pd.DataFrame:
    c = close.astype(float)
    vol = c.pct_change().rolling(VOL_DAYS).std() * np.sqrt(252)
    drop = c / c.rolling(SLIDE_DAYS).max() - 1
    # NaN comparisons are False, so days without enough history never warn for these two
    return pd.DataFrame({
        "fast_moves": (vol > qb.JUMPY_VOL).astype(bool),
        "slide": (drop < -SLIDE_DROP).astype(bool),
        "not_quiet": (~quiet_flags(c)).astype(bool),
    }, index=c.index)


def _rows(c: pd.Series) -> list[dict]:
    if c.empty:
        return []
    flags = warning_flags(c)
    rows = []
    for q in pd.period_range(FIRST_SHOWN, c.index[-1].to_period("Q"), freq="Q"):
        inside = flags[(flags.index >= q.start_time) & (flags.index <= q.end_time)]
        if len(inside) < MIN_DAYS:
            continue   # too few days to label the quarter (or the record has not reached it)
        k = qb.kind(c, q)["kind"]
        w = {}
        for n in WARNINGS:
            on = inside[n].to_numpy()
            if k == "jumpy":
                w[n] = {"first_day": int(np.argmax(on)) + 1 if on.any() else None, "false_alarm_days": None}
            else:
                w[n] = {"first_day": None, "false_alarm_days": int(on.sum())}
        rows.append({"quarter": str(q), "kind": k, "info_only": q.year < FIRST_REAL, "warnings": w})
    return rows


def _stats(rows: list[dict]) -> dict:
    real = [r for r in rows if not r["info_only"]]
    out = {}
    for n in WARNINGS:
        jumpy = [r["warnings"][n]["first_day"] for r in real if r["kind"] == "jumpy"]
        hit = [d for d in jumpy if d is not None]
        calm = [r["warnings"][n]["false_alarm_days"] for r in real if r["kind"] != "jumpy"]
        out[n] = {"jumpy": len(jumpy), "missed": len(jumpy) - len(hit),
                  "median_day": float(np.median(hit)) if hit else None,
                  "false_days": int(sum(calm)), "calm_quarters": len(calm)}
    return out


def _summary(stats: dict) -> str:
    live = {n: s for n, s in stats.items() if s["median_day"] is not None}
    if not live:
        return ("No warning fired in a jumpy quarter since 2024, so none can be called fast. "
                "A threshold can only be picked once there are jumpy quarters to measure.")
    # fewest misses first, then fewest false alarms, then earliest
    best = min(live, key=lambda n: (live[n]["missed"], live[n]["false_days"], live[n]["median_day"]))
    s = live[best]
    return (f"Since 2024 the \"{LABELS[best]}\" warning was the fastest with the fewest misses and false alarms: "
            f"it first fired a median of {s['median_day']:.0f} trading days into a jumpy quarter and "
            f"missed {s['missed']} of {s['jumpy']}. "
            f"It gave a false alarm on {s['false_days']} days across {s['calm_quarters']} smooth or flat quarters.")


def _cell(r: dict, n: str) -> str:
    w = r["warnings"][n]
    if r["kind"] == "jumpy":
        return f"day {w['first_day']}" if w["first_day"] else "never"
    return f"{w['false_alarm_days']} false alarm days"


def _table(rows: list[dict]) -> list[str]:
    head = ["| Quarter | Label | fast moves | slide | not quiet |", "| --- | --- | --- | --- | --- |"]
    return head + [f"| {r['quarter']} | {r['kind']} | " + " | ".join(_cell(r, n) for n in WARNINGS) + " |"
                   for r in rows]


def _md(rows: list[dict]) -> str:
    lines = ["# How early simple warnings notice a jumpy market", "", _summary(_stats(rows)), "",
             "The three warnings, each worked out from that evening's close only:", "",
             f"- **fast moves**: the S&P's daily moves over the last {VOL_DAYS} days work out above "
             f"{qb.JUMPY_VOL:.0%} a year (the same measure that labels a quarter jumpy).",
             f"- **slide**: the S&P closed more than {SLIDE_DROP:.0%} below its highest close of the last "
             f"{SLIDE_DAYS} days.",
             "- **not quiet**: today fails the agreed quiet-day test (`agent.regimes.quiet_flags`).", "",
             "In a jumpy quarter the table shows the trading day (1 = first day) the warning first fired, or "
             "\"never\". In a smooth or flat quarter it shows how many days the warning was on anyway: "
             "those are false alarms.", ""]
    lines += _table([r for r in rows if not r["info_only"]])
    old = [r for r in rows if r["info_only"]]
    if old:
        lines += ["", "## 2019-2023 (information only)", "",
                  "These rows are information only: the summary above does not use them.", ""] + _table(old)
    return "\n".join(lines) + "\n"


def build(close: pd.Series, out_md: Path = OUT_MD, out_json: Path = OUT_JSON) -> dict:
    c = close.astype(float)
    c = c[~c.index.duplicated(keep="last")].sort_index().dropna()
    rows = _rows(c)
    result = {"quarters": rows}
    for p in (Path(out_md), Path(out_json)):
        p.parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text(_md(rows))
    Path(out_json).write_text(json.dumps(result, indent=1))
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=8.0)
    ap.add_argument("--out-md", default=str(OUT_MD))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    a = ap.parse_args(argv)
    from agent.data import load_prices
    spy = load_prices(["SPY"], years=a.years, source=a.source)["SPY"]["close"]
    d = build(spy, Path(a.out_md), Path(a.out_json))
    print(f"{len(d['quarters'])} quarters written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
