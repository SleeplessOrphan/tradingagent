"""Research: does the Wikipedia page-view rule still help at spike levels next to 2x? (aim A3)

The page-view rule (research/attention_signal.py) was "keep" at 2x the usual views but "drop" at 3x, and it changed
only a few trades. If it only works at exactly 2x it is probably luck, so this study runs the same rule (same 3-day
pause) at 1.5x and 2.5x and puts all four levels side by side. 2x and 3x are read from the saved earlier results.

    python -m research.attention_neighbours --source synthetic --years 1
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from research import attention_signal, signal_test
from research.attention_signal import AttentionPause, PAUSE_DAYS, spike_days

OUT_DIR = signal_test.OUT_DIR
INPUT = OUT_DIR / "crowd_attention.csv"
NAME = "attention_neighbours"
NEW_LEVELS = (1.5, 2.5)
EARLIER_LEVELS = (2.0, 3.0)
ALL_LEVELS = (1.5, 2.0, 2.5, 3.0)
TITLE = "# Does the Wikipedia page-view rule still help at nearby spike levels?"
_label = attention_signal._label


def _earlier(level: float) -> dict | None:
    """The saved result of the earlier run, or None if it is missing or unreadable."""
    path = OUT_DIR / f"attention_signal_{_label(level)}.json"
    try:
        res = json.loads(path.read_text())
        if res["verdict"] and res["rows"]:
            return res
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _stats(res: dict) -> dict:
    rows = res["rows"]
    diffs = [(r["signal_return"] - r["plain_return"]) * 100 for r in rows]
    return {"verdict": res["verdict"],
            "wins": sum(d > 1e-9 for d in diffs),    # a tie is not a win
            "avg": sum(diffs) / len(diffs) if diffs else 0.0,
            "changed": sum(int(r.get("trades_changed") or 0) for r in rows)}


def label_for(verdicts: dict[float, str | None]) -> str:
    """'steady' if at least 2 of the levels 1.5x, 2x and 2.5x are "keep", otherwise 'fragile'. 3x never counts."""
    keeps = sum(verdicts.get(lv) == "keep" for lv in (1.5, 2.0, 2.5))
    return "steady" if keeps >= 2 else "fragile"


def _summary(word: str) -> str:
    if word == "steady":
        return ("The page-view rule looks steady: it helped at more than one spike level around 2 times the usual "
                "views, so it is less likely to be luck. Even so, it changes very few trades, so treat it with care.")
    return ("The page-view rule looks fragile: it helped at fewer than two of the levels around 2 times the usual "
            "views, so the earlier good result may be luck. It should not be trusted until more evidence comes in.")


def build_report(results: dict[float, dict], earlier: dict[float, dict | None], counts: dict[float, dict]) -> str:
    verdicts = {lv: results[lv]["verdict"] for lv in results}
    verdicts.update({lv: (earlier[lv]["verdict"] if earlier.get(lv) else None) for lv in earlier})
    out = [TITLE, "", _summary(label_for(verdicts)), "",
           "## The four levels side by side", "",
           attention_signal.SPIKE_LINE, "",
           "| Level | Verdict | Start dates won | Average change in return (points) | Trades changed | "
           "Spike days since Jan 2024 | Where from |", "|" + " --- |" * 7]
    for lv in ALL_LEVELS:
        res = results.get(lv) or earlier.get(lv)
        days = sum(counts[lv].values())
        if res is None:
            out.append(f"| {_label(lv)} | – | – | – | – | {days} | not saved yet |")
            continue
        s = _stats(res)
        src = "this run" if lv in results else "from the earlier run"
        out.append(f"| {_label(lv)} | {s['verdict']} | {s['wins']} of 5 | {s['avg']:+.1f} | {s['changed']} | "
                   f"{days} | {src} |")
    for lv in NEW_LEVELS:
        res = results[lv]
        out += ["", f"## {_label(lv)} the usual views, start date by start date", "",
                f"**Verdict: {res['verdict']}.** {res['reason']}", "",
                "| Start date | Return without | Return with | Trades changed |", "|" + " --- |" * 4]
        for r in res["rows"]:
            out.append(f"| {r['start']} | {attention_signal._pct(r['plain_return'])} | "
                       f"{attention_signal._pct(r['signal_return'])} | {r['trades_changed']} |")
    out += ["", "## What this means", "",
            f"Each level pauses new trades on a stock for {PAUSE_DAYS} trading days after its page views spike. "
            "A level is kept only if it wins from at least 3 of the 5 start dates and its average return is higher. "
            "The rule is called steady when at least 2 of the levels 1.5x, 2x and 2.5x are kept; 3x does not count."]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test the page-view rule at spike levels next to 2x")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = OUT_DIR / f"{NAME}.md"
    if not INPUT.exists():
        report.write_text(attention_signal.MISSING)
        print(attention_signal.MISSING.splitlines()[-1])
        return 0
    table = pd.read_csv(INPUT)
    if attention_signal._clean(table).empty:
        report.write_text(attention_signal.EMPTY)
        print(attention_signal.EMPTY.splitlines()[-1])
        return 0
    counts = {lv: spike_days(table, lv) for lv in ALL_LEVELS}
    # Spikes long before the first trading day cannot pause anything; keep a week of margin so a late-December
    # spike still pauses the first days of January exactly as in the earlier runs.
    recent = table[pd.to_datetime(table["day"], errors="coerce") >= attention_signal.FIRST_DAY - pd.Timedelta(days=7)]
    results = {}
    for lv in NEW_LEVELS:
        name = f"{NAME}_{_label(lv)}"
        results[lv] = signal_test.compare(lambda lv=lv: AttentionPause(recent, lv), name, source=a.source,
                                          years=a.years, out=OUT_DIR / f"{name}.json")
        print(f"{_label(lv)}:", results[lv]["verdict"], "-", results[lv]["reason"])
    earlier = {lv: _earlier(lv) for lv in EARLIER_LEVELS}
    report.write_text(build_report(results, earlier, counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
