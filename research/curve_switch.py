"""Research: step into cash when the champion's own recent result turns bad (aim A4).

A quick replay of the saved day-by-day money curves in research/results/switcher.json (read only), not a backtest.
Timing: the rule looks at closes up to each evening and only changes what the NEXT day holds, so it never peeks.

    python -m research.curve_switch
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CURVES = ROOT / "research" / "results" / "switcher.json"
CHAMPION = ROOT / "scores" / "champion.json"
OUT_DIR = ROOT / "research" / "results"
STARTS = ["2024-01-02", "2024-01-04", "2024-01-09", "2024-01-17", "2024-01-24"]
GRID = [(10, -0.03), (10, -0.05), (20, -0.03), (20, -0.05)]


def simulate(champ: list, cash: list, n: int, level: float) -> dict:
    ch = [float(c[1]) for c in champ]
    ca = [float(c[1]) for c in cash]
    k = len(ch)
    in_cash = [False] * k
    state = False
    for i in range(k - 1):
        if i >= n:
            r = ch[i] / ch[i - n] - 1  # the champion's own result, tracked even while we sit in cash
            if not state and r < level:
                state = True
            elif state and r > 0:
                state = False
        in_cash[i + 1] = state
    eq, peak, dip, c_peak, c_dip = 1.0, 1.0, 0.0, 1.0, 0.0
    for i in range(1, k):
        eq *= ca[i] / ca[i - 1] if in_cash[i] else ch[i] / ch[i - 1]
        peak = max(peak, eq)
        dip = min(dip, eq / peak - 1)
    for v in ch:
        c_peak = max(c_peak, v / ch[0])
        c_dip = min(c_dip, v / ch[0] / c_peak - 1)
    return {"in_cash": in_cash, "return": eq - 1, "worst_dip": dip,
            "champion_return": ch[-1] / ch[0] - 1, "champion_worst_dip": c_dip,
            "switches": sum(a != b for a, b in zip(in_cash, in_cash[1:])),
            "cash_share": sum(in_cash) / k if k else 0.0}


def verdict(rows: list) -> str:
    wins = sum(r["switched_return"] > r["champion_return"] for r in rows)
    avg = sum(r["switched_return"] - r["champion_return"] for r in rows) / len(rows)
    if wins >= 3 and avg > 0:
        return "keep"
    if wins <= 1 or avg < 0:
        return "drop"
    return "needs more data"


def _pick(data: dict, champion_id) -> tuple[list, list]:
    books = data["books"]
    cash = next(b for b in books if b.get("kind") == "cash")["curve"]
    versions = [b for b in books if b.get("kind") == "version"]
    book = next((b for b in versions if b.get("id") == champion_id), versions[0])
    return book["curve"], cash


def build_results(data: dict, champion_id) -> dict:
    champ, cash = _pick(data, champion_id)
    dates = [c[0] for c in champ]
    settings = []
    for n, level in GRID:
        rows = []
        for s in STARTS:
            i = dates.index(s)
            r = simulate(champ[i:], cash[i:], n, level)
            rows.append({"start": s, "switched_return": r["return"], "champion_return": r["champion_return"],
                         "switched_worst_dip": r["worst_dip"], "champion_worst_dip": r["champion_worst_dip"],
                         "switches": r["switches"], "cash_share": r["cash_share"]})
        settings.append({"n": n, "level": level, "verdict": verdict(rows), "rows": rows})
    return {"champion": champion_id, "settings": settings}


def _p(x: float) -> str:
    return f"{x * 100:.1f}%"


def report(res: dict) -> str:
    names = [f"{s['n']} days / {s['level']:.0%}: {s['verdict']}" for s in res["settings"]]
    out = ["# Switch to cash when the champion's own results turn bad", "",
           "We tested stepping into cash whenever the champion's own recent results turn bad, and back in once they "
           f"recover. Verdicts: {'; '.join(names)}.", "",
           "This is a replay of saved money curves (a quick check, not a full backtest); a keeper needs a full "
           "real-price backtest next.", ""]
    for s in res["settings"]:
        n, lv = s["n"], s["level"]
        out += [f"## Last {n} days, {lv:.0%}: {s['verdict']}", "",
                f"- **What is measured:** the champion's own result over the last {n} trading days.",
                f"- **Threshold:** below {lv:.0%}.",
                "- **What happens when it trips:** the next day onwards the money sits in cash.",
                "- **When it switches back:** the day after the champion's own result (still tracked as if it had "
                "traded) climbs back above 0%.", "",
                f"Verdict: **{s['verdict']}** (keep = beats the plain champion from at least 3 of 5 start dates with "
                "a higher average; drop = wins from 1 or fewer or a lower average).", "",
                "| Start | Switched | Champion | Switched worst dip | Champion worst dip | Switches | Days in cash |",
                "| --- | --- | --- | --- | --- | --- | --- |"]
        out += [f"| {r['start']} | {_p(r['switched_return'])} | {_p(r['champion_return'])} | "
                f"{_p(r['switched_worst_dip'])} | {_p(r['champion_worst_dip'])} | {r['switches']} | "
                f"{_p(r['cash_share'])} |" for r in s["rows"]]
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", default=str(CURVES))
    ap.add_argument("--champion", default=str(CHAMPION))
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args(argv)
    try:
        data = json.loads(Path(a.curves).read_text())
        champion_id = None
        try:
            champion_id = json.loads(Path(a.champion).read_text()).get("champion")
        except (OSError, ValueError, AttributeError):
            pass  # no champion file: fall back to the newest version book
        res = build_results(data, champion_id)
    except (OSError, ValueError, KeyError, StopIteration, IndexError, TypeError, AttributeError):
        print("Could not read the saved money curves (missing, unreadable or incomplete), so nothing was written. "
              "Run research/switcher.py first.")
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "curve_switch.json").write_text(json.dumps(res, indent=1))
    (out / "curve_switch.md").write_text(report(res))
    print(f"Saved {out / 'curve_switch.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
