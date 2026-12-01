"""Research: does a big overnight move in Europe give the champion an edge? (aim A2, task 157)

The world markets study (research/world_markets.py) found that when Europe opens sharply up or down before the US
opens, the US market tends to move the other way over the next 5 days. Here each variant is run through the fair
with-and-without test of research/signal_test.py:

  1. skip the champion's new call trades on big-up days
  2. skip its new put trades on big-down days

A day is "big-up" ("big-down") when its Europe opening gap is in the top (bottom) 10% of the gaps of the 250 rows
before it. Only earlier days are used, so nothing from the future leaks in. Trades already open run as usual.

    python -m research.europe_signal [--source auto] [--years 2.5]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from agent.config import ROOT
from agent.overlays import Overlay
from research import signal_test
from research import world_markets
from research.multi_start import START_DATES
from research.multi_start import START_DATES

OUT_DIR = ROOT / "research" / "results"
WINDOW = 250          # earlier trading days the gap is compared with
TAIL = 0.10           # top / bottom 10%
SINCE = pd.Timestamp("2024-01-01")
RANK = {"keep": 2, "needs more data": 1, "drop": 0}


class EuropeGapOverlay(Overlay):
    """Skips new calls on big-up days (skip="call") or new puts on big-down days (skip="put")."""
    only_extra = False

    def __init__(self, gaps: pd.DataFrame, skip: str):
        if skip not in ("call", "put"):
            raise ValueError("skip must be 'call' or 'put'")
        self.skip = skip
        d = pd.DataFrame({"date": pd.to_datetime(gaps["date"]).dt.normalize(),
                          "europe_gap": pd.to_numeric(gaps["europe_gap"], errors="coerce")})
        d = d.sort_values("date").drop_duplicates("date", keep="last")
        self.s = pd.Series(d["europe_gap"].values, index=pd.DatetimeIndex(d["date"]))

    def flag(self, day) -> str | None:
        """"up", "down" or None for this day, judged against the rows dated strictly before it."""
        day = pd.Timestamp(day).normalize()
        today = self.s.get(day, np.nan)
        if pd.isna(today):
            return None
        past = self.s[self.s.index < day].iloc[-WINDOW:].dropna()
        if past.empty:
            return None
        if today > np.percentile(past, 100 * (1 - TAIL)):
            return "up"
        if today < np.percentile(past, 100 * TAIL):
            return "down"
        return None

    def adjust(self, i, day, fc):
        is_call = fc.p_up >= 0.5
        if is_call and self.skip == "call" and self.flag(day) == "up":
            return None
        if not is_call and self.skip == "put" and self.flag(day) == "down":
            return None
        return fc

    def extra(self, i, day, forecasts) -> list:
        return []


VARIANTS = [
    {"skip": "call", "name": "europe_signal_call", "title": "Skip new calls on big-up days", "kind": "big-up",
     "rule": "the Europe opening gap of the day (average of the UK, Euro Stoxx 50 and DAX indexes), compared with "
             "the gaps of the 250 trading days before it"},
    {"skip": "put", "name": "europe_signal_put", "title": "Skip new puts on big-down days", "kind": "big-down",
     "rule": "the Europe opening gap of the day (average of the UK, Euro Stoxx 50 and DAX indexes), compared with "
             "the gaps of the 250 trading days before it"},
]


def _get_gaps(source: str) -> tuple[pd.DataFrame | None, str]:
    """(table with date + europe_gap, "") or (None, plain-English reason). Never raises."""
    try:
        px = world_markets._download(list(world_markets.US) + list(world_markets.EUROPE))
        if not px or "SPY" not in px:
            return None, "The download of market prices failed: nothing usable came back."
        t = world_markets.build_table(px)
        g = t["europe_gap"].dropna()
    except Exception:
        return None, "The download of market prices failed, so the Europe opening gaps could not be worked out."
    if g.empty:
        return None, "The download came back without any European index prices, so there are no Europe opening gaps."
    out = g.rename("europe_gap").rename_axis("date").reset_index()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out, ""


def _count_big_days(gaps: pd.DataFrame) -> tuple[int, int]:
    o = EuropeGapOverlay(gaps, "call")
    flags = [o.flag(d) for d in o.s.index if d >= SINCE]
    return flags.count("up"), flags.count("down")


def _pct(x) -> str:
    return signal_test._pct(x)


def _variant_section(v: dict, res: dict) -> list[str]:
    out = [f"## {v['title']}", "",
           f"- What is measured: {v['rule']}.",
           f"- Threshold: a day is {v['kind']} when its gap is in the {'top' if v['kind'] == 'big-up' else 'bottom'} 10%.",
           f"- When it trips: the champion does not open new {v['skip']}s that day; trades already open run as usual.", "",
           f"Verdict: {res['verdict']}. {res['reason']}", "",
           "| Start date | Return without | Return with | S&P 500 | Trades without | Trades with | Trades changed |",
           "|" + " --- |" * 7]
    for nominal, r in zip(START_DATES, res["rows"]):
        out.append(f"| {nominal} | {_pct(r['plain_return'])} | {_pct(r['signal_return'])} | {_pct(r['spy_return'])} | "
                   f"{r['plain_trades']} | {r['signal_trades']} | {r['trades_changed']} |")
    return out + [""]


GAP_SENTENCE = ("The opening gap is how far a market's first price of the day sits above or below its price at "
                "yesterday's close, and Europe's is known hours before the US market opens.")


def _failed_report(why: str) -> str:
    return "\n".join([
        "# Europe opening gap test", "",
        "The Europe download failed, so the champion could not be tested with this signal. "
        "The verdict is needs more data until the prices can be fetched.", "",
        GAP_SENTENCE, "", why, "",
        "Verdict: needs more data. Nothing was tested, so nothing is kept or dropped.", ""])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Skip the champion's new trades after a big overnight move in Europe")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gaps, why = _get_gaps(a.source)
    if gaps is None:
        print(why)
        (OUT_DIR / "europe_signal.md").write_text(_failed_report(why))
        return 0
    gaps.to_csv(OUT_DIR / "europe_gaps.csv", index=False)

    results = []
    for v in VARIANTS:
        res = signal_test.compare(lambda s=v["skip"]: EuropeGapOverlay(gaps, s), v["name"],
                                  source=a.source, years=a.years)
        results.append((v, res))
    best_v, best = max(results, key=lambda p: (RANK.get(p[1]["verdict"], 0),
                                               sum(r["signal_return"] - r["plain_return"] for r in p[1]["rows"])))
    n_up, n_down = _count_big_days(gaps)
    lines = ["# Europe opening gap test", "",
             f"The best variant was to {best_v['title'][0].lower() + best_v['title'][1:]}, and its verdict is {best['verdict']}. "
             f"The other variant was tested the same way and is reported below.", "",
             GAP_SENTENCE, "",
             f"Since January 2024 there were {n_up} big-up days (a gap in the top 10% of the 250 days before it).",
             f"Since January 2024 there were {n_down} big-down days (a gap in the bottom 10% of the 250 days before it).",
             ""]
    for v, res in results:
        lines += _variant_section(v, res)
    moved = [(n, r["start"]) for n, r in zip(START_DATES, results[0][1]["rows"]) if str(r["start"]) != n]
    if moved:   # the price history may begin later than the planned start, so say which day each run really began
        lines += ["## First day traded", "", "| Day the run began | Planned start date |", "| --- | --- |"]
        lines += [f"| {a} | {n} |" for n, a in moved] + [""]
    (OUT_DIR / "europe_signal.md").write_text("\n".join(lines))
    for v, res in results:
        print(v["name"], res["verdict"], "-", res["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
