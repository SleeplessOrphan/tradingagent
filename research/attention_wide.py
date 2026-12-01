"""Research: the Wikipedia page-view rule (2x, 3-day pause) from all 21 start days and over the last 6 months (aim A3).

research/attention_signal.py tested the rule from 5 start dates, where it won from 4 but by small amounts. Here the
champion is traded with and without the same rule from every trading day between 28 Dec 2023 and 29 Jan 2024 (the
start days of research/multi_start_wide.py), plus one extra pair over only the last 6 months. Nothing new is
backtested here: signal_test._one does every run and AttentionPause is the earlier overlay, imported not copied.

    python -m research.attention_wide --source synthetic --years 3.5 --first 2024-01-02 --last 2024-01-04
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd

from agent.config import BACKTEST, TRAIN_UNIVERSE, WATCHLIST
from agent.version_pack import REAL_SHARE
from research import signal_test as st
from research.attention_signal import INPUT, AttentionPause
from research.multi_start import FIRST_REAL_DAY
from research.multi_start_wide import FIRST, LAST, start_days

OUT = st.OUT_DIR / "attention_wide.json"
THRESHOLD = 2.0
LAST6_YEARS = 0.5
KEEP_SHARE = 0.6
TITLE = "# The Wikipedia page-view rule from every start day and over the last 6 months"


def _is_estimated(r: dict) -> bool:
    shares = (r.get("plain_real_share"), r.get("signal_real_share"))
    return any(s is None or s < REAL_SHARE - 1e-9 for s in shares)


def decide_wide(rows: list[dict], last6: dict | None) -> dict:
    """still keep / drop / needs more data, from the counted (not estimated) start days only."""
    counted = [r for r in rows if not _is_estimated(r)]
    n = len(counted)
    if not n:
        return {"verdict": "needs more data", "reason": "No start day had at least 90% of its trades priced from "
                "real option prices, so nothing can be counted yet."}
    wins = sum(1 for r in counted if r["signal_return"] > r["plain_return"])   # a tie is not a win
    avg_with = sum(r["signal_return"] for r in counted) / n
    avg_without = sum(r["plain_return"] for r in counted) / n
    base = f"With the rule the champion did better from {wins} of {n} counted start days"
    if wins * 2 < n:
        return {"verdict": "drop", "reason": f"{base}, fewer than half, so the rule is not helping."}
    held = bool(last6) and last6["signal_return"] >= last6["plain_return"]
    if wins >= KEEP_SHARE * n - 1e-9 and avg_with > avg_without and held:
        return {"verdict": "still keep", "reason": f"{base} (at least 60%), its average return is higher, and the "
                "last 6 months were not worse."}
    return {"verdict": "needs more data", "reason": f"{base}, which is not enough to keep it and not bad enough to "
            "drop it, or its average or the last 6 months did not back it up."}


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def build_report(data: dict, title: str = TITLE, level: str = "") -> str:
    """title and level (e.g. ' at 1.5 times the usual views') let other levels reuse this; defaults give the 2x text."""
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
    out = [title, "",
           f"Trading with the page-view rule{level} did better than trading without it from {wins} of {len(counted)} counted "
           f"start days. Over the last 6 months {tail}.", "",
           f"**Verdict: {data['verdict']}.** {data['reason']}", "",
           f"{left} start day{'s' if left != 1 else ''} had fewer than 90% of trades priced from real option prices "
           "and "
           f"{'was' if left == 1 else 'were'} marked estimated and left out of the count and the averages.", ""]
    if last6:
        out += ["## Last 6 months", "",
                f"Return with the rule: {_pct(last6['signal_return'])}. Return without it: {_pct(last6['plain_return'])}. "
                f"S&P 500: {_pct(last6.get('spy_return'))}.", ""]
    out += ["## Every start day", "",
            "| Start | Return without | Return with | S&P 500 | Trades changed | Real-priced | Counted |",
            "|" + " --- |" * 7]
    for r in rows:
        shares = [s for s in (r["plain_real_share"], r["signal_real_share"])]
        share = None if None in shares else min(shares)
        out.append(f"| {r['start']} | {_pct(r['plain_return'])} | {_pct(r['signal_return'])} | {_pct(r['spy_return'])} | "
                   f"{r['trades_changed']} | {_pct(share)} | {'estimated' if r['estimated'] else 'yes'} |")
    out += ["", "Trades already open are never closed early; only new trades are skipped."]
    return "\n".join(out) + "\n"


def _pair(cls, prices, years, table, strategy, threshold: float = THRESHOLD) -> dict:
    plain = st._one(cls, prices, years, None, strategy)
    sig = st._one(cls, prices, years, AttentionPause(table, threshold), strategy)   # fresh: overlays keep state
    return {"plain_return": plain["full"]["total_return"], "signal_return": sig["full"]["total_return"],
            "spy_return": plain.get("spy_return"), "trades_changed": len(st._keys(plain) ^ st._keys(sig)),
            "plain_real_share": st._share(plain), "signal_real_share": st._share(sig)}


def _save(out: Path, rows: list[dict], last6: dict | None, source: str, final: bool, threshold: float = THRESHOLD,
          title: str = TITLE, level: str = "") -> dict:
    data = {"source": source, "threshold": threshold, "rows": rows, "last6": last6}
    data.update(decide_wide(rows, last6) if final else {"verdict": None, "reason": "run not finished"})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1, default=str))
    if final:
        out.with_suffix(".md").write_text(build_report(data, title, level))
    return data


def run(source: str, years: float | None, first: str, last: str, out: Path, threshold: float = THRESHOLD,
        title: str = TITLE, level: str = "") -> dict:
    from agent.data import load_prices
    from agent.improve.loop import real_years
    from agent.models.challengers import load_file
    from agent.regimes import CHALLENGERS

    table = pd.read_csv(INPUT)
    _, stem = st.champion_file()
    strategy = None
    if source == "synthetic":   # same offline stand-in as signal_test.compare: the baseline model, trading on any lean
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
        r = _pair(cls, prices, round(years - off / 252, 4), table, strategy, threshold)
        rows.append({"start": day, **r, "estimated": _is_estimated(r)})
        _save(out, rows, None, source, False, threshold, title, level)
        print(day, r["plain_return"], r["signal_return"], flush=True)
    last6 = _pair(cls, prices, LAST6_YEARS, table, strategy, threshold)
    return _save(out, rows, last6, source, True, threshold, title, level)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Page-view rule at 2x from every start day and over the last 6 months")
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
