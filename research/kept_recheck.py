"""Research: re-check the four kept signal rules against today's champion (aim A3).

Each rule is rebuilt with the overlay its own study uses and run through signal_test.compare under the same result
name as before, so the verdicts page shows it as tested against today's champion. The report is rewritten after every
rule, so a crash or a time-out never loses what already finished.

    python -m research.kept_recheck --source synthetic --years 1
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from research import attention_neighbours, attention_signal, earnings_days, signal_test

OUT_DIR = signal_test.OUT_DIR
TITLE = "# Do the four kept rules still help today's champion?"
# (result name, plain label, which input table it needs)
RULES = [("attention_signal_2x", "Page views at 2x", "attention"),
         ("attention_neighbours_1.5x", "Page views at 1.5x", "attention"),
         ("attention_neighbours_2.5x", "Page views at 2.5x", "attention"),
         ("earnings_days_v1_day_before_and_day_of", "Earnings-report pause", "earnings")]


def _old(name: str) -> dict | None:
    try:
        res = json.loads((OUT_DIR / f"{name}.json").read_text())
        return {"verdict": res["verdict"], "champ": res.get("champion_version") or "unknown"}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _stats(res: dict) -> tuple[int, float]:
    diffs = [(r["signal_return"] - r["plain_return"]) * 100 for r in res["rows"]]
    return sum(d > 1e-9 for d in diffs), sum(diffs) / len(diffs)   # a tie is not a win


def build_report(state: dict) -> str:
    """state: name -> {'old', 'new' (compare result or None), 'problem' (a sentence or None)}."""
    done = [s for s in state.values() if s["new"]]
    keeps = sum(s["new"]["verdict"] == "keep" for s in done)
    champs = sorted({s["new"]["champion_version"] for s in done})
    today = " and ".join(champs) if champs else "today's champion"
    out = [TITLE, "",
           f"{keeps} of the 4 rules we kept are still keep when tested against {today}. "
           "A rule counts as keep only if it won from at least 3 of the 5 start dates."]
    problems = [s["problem"] for s in state.values() if s["problem"]]
    for p in problems:
        out += ["", p]
    out += ["", "| Rule | Old verdict | Old champion | New verdict | New champion | Start dates won | "
                "Average change (points) |", "|" + " --- |" * 7]
    for name, label, _ in RULES:
        s = state.get(name)
        old = s["old"] if s else _old(name)
        ov, oc = (old["verdict"], old["champ"]) if old else ("no old result", "–")
        if s is None:
            out.append(f"| {label} | {ov} | {oc} | not run yet | – | – | – |")
        elif s["new"]:
            wins, avg = _stats(s["new"])
            out.append(f"| {label} | {ov} | {oc} | {s['new']['verdict']} | {s['new']['champion_version']} | "
                       f"{wins} of 5 | {avg:+.1f} |")
        else:
            out.append(f"| {label} | {ov} | {oc} | skipped | – | – | – |")
    return "\n".join(out) + "\n"


def _setup() -> tuple[dict, dict]:
    """(name -> function building a fresh overlay, name -> plain sentence for rules that cannot run)."""
    skipped = {}
    table = None
    try:
        table = pd.read_csv(attention_signal.INPUT)
        if attention_signal._clean(table).empty:
            table = None
    except (OSError, ValueError):
        pass
    # Same trim as attention_neighbours: spikes long before the first trading day cannot pause anything.
    recent = None
    if table is not None:
        recent = table[pd.to_datetime(table["day"], errors="coerce")
                       >= attention_signal.FIRST_DAY - pd.Timedelta(days=7)]
    dates = earnings_days.load_dates()
    for name, label, need in RULES:
        if need == "attention" and table is None:
            skipped[name] = (f"The {label} rule was skipped because the page-views table (crowd_attention.csv) is "
                             "missing or empty, so its old result is unchanged.")
        elif need == "earnings" and not any(len(v) for v in dates.values()):
            skipped[name] = (f"The {label} rule was skipped because no earnings dates could be loaded, "
                             "so its old result is unchanged.")
    makers = {"attention_signal_2x": lambda: attention_signal.AttentionPause(table, 2.0),
              "attention_neighbours_1.5x": lambda: attention_neighbours.AttentionPause(recent, 1.5),
              "attention_neighbours_2.5x": lambda: attention_neighbours.AttentionPause(recent, 2.5),
              "earnings_days_v1_day_before_and_day_of": lambda: earnings_days.EarningsPause(dates, 1)}
    return makers, skipped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Re-run the four kept signal rules against today's champion")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    makers, skipped = _setup()
    state: dict = {}
    for name, label, _ in RULES:
        entry = {"old": _old(name), "new": None, "problem": skipped.get(name)}   # read before the run overwrites it
        if name not in skipped:
            try:
                # looked up at call time; the result goes to the same file name as before
                entry["new"] = signal_test.compare(makers[name], name, source=a.source, years=a.years,
                                                   out=OUT_DIR / f"{name}.json")
                print(f"{name}:", entry["new"]["verdict"], "-", entry["new"]["reason"])
            except Exception as e:   # one broken rule must not stop the other three
                msg = f"{type(e).__name__}: {e}".replace("\n", " ")
                entry["problem"] = (f"The {label} rule ({name}) failed and was not re-checked, so its old result "
                                    f"is unchanged. Reason: {msg}")
        state[name] = entry
        (OUT_DIR / "kept_recheck.md").write_text(build_report(state))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
