"""Research: do spikes in put buying give the champion an edge? (aim A2)

Reads the put/call table saved by research/put_call.py (never runs that loader). A day's figures only count from
their public date (`put_call.known_by`), never from the earlier trade date. A spike day has `spike` >= 1.5.
Two rules are judged by the with-and-without test of research/signal_test.py, each lasting 2 trading days from the
public date:

    follow the fear:       skip the champion's NEW call trades
    bet against the fear:  skip its NEW put trades

    python -m research.put_call_signal --source synthetic --years 1
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from agent.overlays import Overlay
from research import put_call, signal_test
from research.multi_start import START_DATES

OUT_DIR = signal_test.OUT_DIR
INPUT = OUT_DIR / "put_call.csv"
NAME = "put_call_signal"
THRESHOLD = 1.5
PAUSE_DAYS = 2   # the public date itself and the next trading day
VARIANTS = {"call": "follow the fear", "put": "bet against the fear"}
SINCE = pd.Timestamp("2024-01-01")
_WHAT = ("What is measured: the equity put/call ratio of the day, divided by its average over the 20 days before. "
         "Threshold: a spike is a value of 1.5 or more. ")
RULES = {
    "call": _WHAT + "What happens when it trips: for 2 trading days from the day the figures are public, "
                    "the champion skips new call trades (it follows the fear). Puts and open trades run as usual.",
    "put": _WHAT + "What happens when it trips: for 2 trading days from the day the figures are public, "
                   "the champion skips new put trades (it bets against the fear). Calls and open trades run as usual.",
}
TITLE = "# Do spikes in put buying help the champion?"


class PutCallPause(Overlay):
    """Skip new calls (skip="call") or new puts (skip="put") for 2 trading days after a spike is public."""
    only_extra = False

    def __init__(self, table: pd.DataFrame, skip: str):
        self.skip = skip
        t = table.copy()
        if t.empty or not {"public_date", "spike"} <= set(t.columns):
            t = pd.DataFrame(columns=put_call.COLUMNS)
        t["spike"] = pd.to_numeric(t["spike"], errors="coerce")
        t["public_date"] = pd.to_datetime(t["public_date"])
        self.table = t[t["spike"] >= THRESHOLD]   # blank (NaN) never trips

    def adjust(self, i, day, fc):
        is_call = fc.p_up >= 0.5
        if is_call != (self.skip == "call"):
            return fc
        today = pd.Timestamp(day).normalize()
        public = put_call.known_by(self.table, today)   # the trade date is never used
        if public.empty:
            return fc
        first = public["public_date"].dt.normalize()
        last = put_call._next_trading_day(first)         # skips weekends and market holidays
        if ((first <= today) & (today <= last)).any():
            return None
        return fc


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _mean_gain(res: dict) -> float:
    rows = res["rows"]
    return float(np.mean([(r["signal_return"] or 0) - (r["plain_return"] or 0) for r in rows])) if rows else 0.0


def _explain(spikes: int | None) -> list[str]:
    out = ["The put/call ratio is how many bets on a fall (puts) traders made for each bet on a rise (calls) that day.",
           "",
           "A spike is a day when that ratio is far above its usual level, here 1.5 times its recent average or more.",
           ""]
    if spikes is not None:
        out += [f"Spike days found since January 2024: {spikes} days in all.", ""]
    return out


def no_data_report() -> str:
    return "\n".join([
        TITLE, "",
        "The put/call loader has no data yet, so nothing could be tested. The verdict is needs more data.", "",
        *_explain(None),
        "Run `python -m research.put_call` with internet access to fill research/results/put_call.csv, "
        "then run this study again.", ""])


def build_report(results: dict, spikes: int) -> str:
    order = {"keep": 0, "needs more data": 1, "drop": 2}
    best = min(results, key=lambda v: (order[results[v]["verdict"]], -_mean_gain(results[v])))
    out = [TITLE, "",
           f"The best rule was \"{VARIANTS[best]}\", with the verdict {results[best]['verdict']}. "
           "Each rule was tried with and without it from the 5 start dates, using only figures already public.", "",
           *_explain(spikes)]
    for v, res in results.items():
        changed = sum(int(r.get("trades_changed") or 0) for r in res["rows"])
        out += [f"## The \"{VARIANTS[v]}\" rule", "", RULES[v], "",
                f"The rule changed {changed} trades in total.", "",
                f"**Verdict for \"{VARIANTS[v]}\": {res['verdict']}.** {res['reason']}", "",
                "| Start date | Return without | Return with | Trades without | Trades with | Trades changed | "
                "Real-priced with |", "|" + " --- |" * 7]
        for r in res["rows"]:
            out.append(f"| {r['start']} | {_pct(r['plain_return'])} | {_pct(r['signal_return'])} | "
                       f"{r['plain_trades']} | {r['signal_trades']} | {r['trades_changed']} | "
                       f"{_pct(r.get('signal_real_share'))} |")
        # The table above shows the day trading really began; this one is keyed by the 5 planned start dates.
        out += ["", "| Planned start date | First trading day | Better with the rule? |", "| --- | --- | --- |"]
        for planned, r in zip(START_DATES, res["rows"]):
            better = (r["signal_return"] or 0) > (r["plain_return"] or 0)
            out.append(f"| {planned} | {r['start']} | {'yes' if better else 'no'} |")
        out.append("")
    out += ["## What this means", "",
            "Figures count from the day after they were measured, when they are public. A rule is kept only if it "
            "wins from at least 3 of the 5 start dates, its average return is higher, and every run priced at least "
            "90% of its trades from real option prices."]
    return "\n".join(out) + "\n"


def _load_table() -> pd.DataFrame | None:
    if not INPUT.exists():
        return None
    try:
        return pd.read_csv(INPUT)
    except (pd.errors.EmptyDataError, OSError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test pausing calls or puts after a spike in put buying")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = OUT_DIR / f"{NAME}.md"
    table = _load_table()
    if table is None or table.empty:
        report.write_text(no_data_report())
        print("The put/call loader has no data yet, so the verdict is needs more data.")
        return 0
    spike_days = PutCallPause(table, "call").table
    spikes = int((pd.to_datetime(spike_days["trade_date"]) >= SINCE).sum()) if "trade_date" in spike_days else 0
    results = {}
    for v in VARIANTS:
        name = f"{NAME}_{v}"
        results[v] = signal_test.compare(lambda v=v: PutCallPause(table, v), name, source=a.source,
                                         years=a.years, out=OUT_DIR / f"{name}.json")
        print(f"{VARIANTS[v]}:", results[v]["verdict"], "-", results[v]["reason"])
    report.write_text(build_report(results, spikes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
