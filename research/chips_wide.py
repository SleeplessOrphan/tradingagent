"""Research: the chips rule (pause new chip-maker trades for 2 trading days after a chip export announcement) from all
21 start days and over the last 6 months (aim A3).

research/policy_signal.py found the rule "keep", but it changed only 1 to 5 trades per start date, so it could be luck.
Here the champion is traded with and without PolicyPause(table, "chips") from every trading day between 28 Dec 2023 and
29 Jan 2024, plus one pair over only the last 6 months. Nothing new is backtested: signal_test._one does every run, and
the start days, verdict rules and overlay are imported from the earlier studies.

    python -m research.chips_wide --source synthetic --years 3.5 --first 2024-01-02 --last 2024-01-04
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

from agent.config import BACKTEST, TRAIN_UNIVERSE, WATCHLIST
from research import policy_signal as ps
from research import signal_test as st
from research.attention_wide import LAST6_YEARS, _is_estimated, _pct, decide_wide
from research.multi_start import FIRST_REAL_DAY
from research.multi_start_wide import FIRST, LAST, start_days
from research.policy_signal import PolicyPause

OUT = st.OUT_DIR / "chips_wide.json"
INPUT = ps.INPUT
TOPIC = "chips"
TITLE = "# The chips rule from every start day and over the last 6 months"

__all__ = ["decide_wide", "PolicyPause", "start_days", "FIRST", "LAST", "OUT", "INPUT"]


def build_report(data: dict) -> str:
    rows, last6 = data["rows"], data.get("last6")
    counted = [r for r in rows if not r["estimated"]]
    wins = sum(1 for r in counted if r["signal_return"] > r["plain_return"])
    left = len(rows) - len(counted)
    if last6:
        held = last6["signal_return"] >= last6["plain_return"]
        tail = ("it held up" if held else "it did not hold up") + (
            f", returning {_pct(last6['signal_return'])} with the rule against {_pct(last6['plain_return'])} without")
    else:
        tail = "the last 6 months were not run"
    out = [TITLE, "",
           f"Pausing chip-maker trades after a chip export announcement did better than not pausing from {wins} of "
           f"{len(counted)} counted start days. Over the last 6 months {tail}.", "",
           f"**Verdict: {data['verdict']}.** {data['reason']}", "",
           f"{left} start day{'s' if left != 1 else ''} had fewer than 90% of trades priced from real option prices "
           f"and {'was' if left == 1 else 'were'} marked estimated and left out of the count and the averages.", ""]
    if last6:
        out += ["## Last 6 months", "",
                f"Return with the rule: {_pct(last6['signal_return'])}. Return without it: {_pct(last6['plain_return'])}. "
                f"S&P 500: {_pct(last6.get('spy_return'))}.", ""]
    out += ["## Every start day", "",
            "| Start | Return without | Return with | S&P 500 | Trades changed | Real-priced | Counted |",
            "|" + " --- |" * 7]
    for r in rows:
        shares = (r["plain_real_share"], r["signal_real_share"])
        share = None if None in shares else min(shares)
        out.append(f"| {r['start']} | {_pct(r['plain_return'])} | {_pct(r['signal_return'])} | {_pct(r['spy_return'])} | "
                   f"{r['trades_changed']} | {_pct(share)} | {'estimated' if r['estimated'] else 'yes'} |")
    out += ["", "Trades already open are never closed early; only new trades are skipped."]
    return "\n".join(out) + "\n"


def _pair(cls, prices, years, table, strategy) -> dict:
    plain = st._one(cls, prices, years, None, strategy)
    sig = st._one(cls, prices, years, PolicyPause(table, TOPIC), strategy)   # fresh: overlays keep state
    return {"plain_return": plain["full"]["total_return"], "signal_return": sig["full"]["total_return"],
            "spy_return": plain.get("spy_return"), "trades_changed": len(st._keys(plain) ^ st._keys(sig)),
            "plain_real_share": st._share(plain), "signal_real_share": st._share(sig)}


def _save(out: Path, rows: list[dict], last6: dict | None, source: str, final: bool) -> dict:
    data = {"source": source, "topic": TOPIC, "rows": rows, "last6": last6}
    data.update(decide_wide(rows, last6) if final else {"verdict": None, "reason": "run not finished"})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1, default=str))
    if final:
        out.with_suffix(".md").write_text(build_report(data))
    return data


def run(table, source: str, years: float | None, first: str, last: str, out: Path) -> dict:
    from agent.data import load_prices
    from agent.improve.loop import real_years
    from agent.models.challengers import load_file
    from agent.regimes import CHALLENGERS

    _, stem = st.champion_file()
    strategy = None
    if source == "synthetic":   # same offline stand-in as signal_test.compare
        from agent.model import ForecastModel
        from agent.strategy import for_model
        cls = ForecastModel
        strategy = replace(for_model(cls), up_threshold=0.5, down_threshold=0.5)
    else:
        cls = load_file(CHALLENGERS / f"{stem}.py", stem)
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    rough = years or round((date.today() - FIRST_REAL_DAY).days / 365.25, 4)
    prices = load_prices(universe, years=rough + BACKTEST.warmup_years, source=source)
    years = years or real_years(prices) or rough
    rows: list[dict] = []
    for day, off in start_days(prices, first, last):
        r = _pair(cls, prices, round(years - off / 252, 4), table, strategy)
        rows.append({"start": day, **r, "estimated": _is_estimated(r)})
        _save(out, rows, None, source, final=False)
        print(day, r["plain_return"], r["signal_return"], flush=True)
    last6 = _pair(cls, prices, LAST6_YEARS, table, strategy)
    return _save(out, rows, last6, source, final=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chips rule from every start day and over the last 6 months")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--first", default=FIRST)
    ap.add_argument("--last", default=LAST)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    table = ps._load_table()
    if table is None or table.empty:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        msg = (f"{TITLE}\n\nThere are no announcements to test yet: the Federal Register table ({INPUT.name}) is "
               "missing or empty. Run `python -m research.policy_news` with internet access first, then run this "
               "study again.\n")
        a.out.with_suffix(".md").write_text(msg)
        print(msg.splitlines()[-1])
        return 0
    res = run(table, a.source, a.years, a.first, a.last, a.out)
    print(res["verdict"], "-", res["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
