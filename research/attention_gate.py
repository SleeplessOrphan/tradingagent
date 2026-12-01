"""Research: run the Wikipedia page-view rule through the official promotion check (aim A3). Promotes nothing.

The rule (pause a stock's new trades for 3 trading days after its page views reach 2x the usual) is turned into a
candidate model file: the current champion's own code plus a small subclass that answers "coin flip" (p_up 0.5, so
no trade opens) on those days. The file is saved for reading and handed to `research.gate_check.check`, the same
check the improvement loop uses. Candidate models may not read files, so the spike dates are written into the file.

    python -m research.attention_gate --source auto
    python -m research.attention_gate --build-only      # only write the candidate file (offline)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from agent.config import ROOT
from research import attention_signal, gate_check

OUT_DIR = ROOT / "research" / "results"
INPUT = OUT_DIR / "crowd_attention.csv"
CHAMPION_JSON = ROOT / "scores" / "champion.json"
CHALLENGER_DIR = ROOT / "agent" / "models" / "challengers"
THRESHOLD = 2.0
BASE_NAME = "ChampionBase"
TITLE = "# The Wikipedia page-view rule through the official promotion check"

# Added after the champion's code. The window maths mirrors AttentionPause: the weekdays after the public date.
SUBCLASS = '''

class Challenger({base}):
    """The champion, but a coin flip for a stock on the {days} trading days after a 2x page-view spike is public."""

    def fit(self, data, as_of=None):
        super().fit(data, as_of)
        return self

    def _paused(self, symbols, dates):
        syms = np.array([str(s).upper() for s in symbols])
        days = pd.to_datetime(pd.Series(list(dates))).values.astype("datetime64[D]")
        out = np.zeros(len(syms), dtype=bool)
        for sym, public in PAGE_VIEW_SPIKE_PUBLIC_DATES.items():
            hit = np.where(syms == sym)[0]
            if not len(hit):
                continue
            for p in np.array(public, dtype="datetime64[D]"):
                after = np.busday_count(p + np.timedelta64(1, "D"), days[hit] + np.timedelta64(1, "D"))
                out[hit] |= (after >= 1) & (after <= {days})
        return out

    def predict_proba(self, rows):
        p = np.array(super().predict_proba(rows), dtype=float)
        p[self._paused(rows["symbol"], rows["date"])] = 0.5
        return p

    def forecast(self, rows):
        fc = super().forecast(rows)
        paused = self._paused([f.symbol for f in fc], [f.date for f in fc])
        return [Forecast(f.symbol, f.date, 0.5) if m else f for f, m in zip(fc, paused)]
'''


def spike_public_dates(table: pd.DataFrame) -> dict[str, list[str]]:
    """Per ticker, the public dates of every spike at or above the threshold (blank spikes never count)."""
    t = attention_signal._clean(table)
    t = t[t["spike"] >= THRESHOLD]
    return {k: sorted({d.strftime("%Y-%m-%d") for d in g["available"]}) for k, g in t.groupby("ticker")}


def build_candidate(champion_code: str, spikes: dict[str, list[str]]) -> str:
    if not re.search(r"^class Challenger\b", champion_code, re.M):
        raise ValueError("the champion's model file has no Challenger class")
    base = re.sub(r"\bChallenger\b", BASE_NAME, champion_code)
    imports = ["import numpy as np", "import pandas as pd", "from agent.model import Forecast"]
    extra = [i for i in imports if i not in base]
    head = "\n".join(extra)
    consts = ("\n\n# Day each 2x page-view spike became public, per stock (written in, as candidates may not read files).\n"
              f"PAGE_VIEW_SPIKE_PUBLIC_DATES = {json.dumps(spikes, indent=1)}\n")
    # The new imports go after the champion's `from __future__` line, which must stay first.
    lines = base.rstrip("\n").split("\n")
    at = max([i + 1 for i, ln in enumerate(lines) if ln.startswith("from __future__")] or [0])
    code = "\n".join(lines[:at] + ([head] if head else []) + lines[at:]).rstrip("\n")
    return code + "\n" + consts + SUBCLASS.format(base=BASE_NAME, days=attention_signal.PAUSE_DAYS)


NOTES = {
    "challenger_real_prices": "too few of the new version's trades used real option prices",
    "champion_real_prices": "too few of the champion's trades used real option prices",
    "beats_by_margin": "it did not beat the champion by enough",
    "wins_enough_windows": "it won too few of the test periods",
    "holdout_not_worse": "it did worse than the champion over the most recent period",
    "drawdown_not_bigger": "its worst dip was bigger than the champion's",
    "has_trades": "it made no trades",
    "no_window_much_worse": "in one test period it did much worse than the champion",
}


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _dip(x) -> str:
    return "n/a" if x is None else f"{abs(x) * 100:.1f}%"


def _share(p) -> str:
    p = p or {}
    n = p.get("trades_in_real_period")
    return _pct(p.get("trades_real_priced") / n) if n else "n/a"


def _why(names) -> str:
    return "; ".join(NOTES.get(n, n.replace("_", " ")) for n in names)


DESCRIPTION = "skips new trades for 3 trading days after a stock's Wikipedia page views reach 2 times the usual"
CANDIDATE_FILE = "attention_gate_candidate.py"


def _points(x: float) -> str:
    """A return gap as points, e.g. 0.0018 -> '0.18', 0.002 -> '0.2'."""
    return f"{x * 100:.2f}".rstrip("0").rstrip(".")


def _fail_reason(v: dict, ok: int, n: int) -> str:
    """The real reason(s) the check failed, read from the saved verdict."""
    from agent.config import IMPROVE
    need, margin, avg = int(v.get("min_pass") or 3), IMPROVE.gate_margin, v.get("avg_delta")
    few = ok < need
    small = avg is not None and avg < margin
    lead = f"{_points(avg)} points" if avg is not None else "n/a"
    bar = f"{_points(margin)} points"
    if few and small:
        return (f"too few start dates passed ({ok} of {n}, with {need} needed), and the average lead over the "
                f"champion was too small ({lead}, with {bar} needed).")
    if few:
        return f"too few start dates passed ({ok} of {n}, with {need} needed)."
    if small:
        return (f"enough start dates passed ({ok} of {n}), but the average lead over the champion was too small "
                f"({lead}, with {bar} needed).")
    return "it did not meet the check's other conditions (see the table)."


def _champion_line(res: dict) -> str:
    used = res.get("champion")
    if not used:
        return ""
    try:
        today = json.loads(CHAMPION_JSON.read_text()).get("model_key")
    except (OSError, ValueError):
        today = None
    if today is None or today == used:
        return f"It was checked against champion `{used}`, which is still today's champion."
    return (f"It was checked against champion `{used}`, which is no longer today's champion "
            f"(today's is `{today}`), so the check should be re-run before any decision.")


def build_report(res: dict, title: str = TITLE, description: str = DESCRIPTION,
                 candidate_file: str = CANDIDATE_FILE) -> str:
    v = res.get("verdict") or {}
    starts = res.get("starts") or []
    n, ok = int(v.get("starts") or len(starts)), int(v.get("passed_starts") or 0)
    rule = "The page-view rule" if title == TITLE else "The rule"
    if v.get("passed"):
        summary = (f"{rule} passed the official promotion check, winning from {ok} of {n} start dates. "
                   "It still needs Kirsten's decision before it could become the champion.")
    else:
        summary = f"{rule} failed the official promotion check. The reason: {_fail_reason(v, ok, n)}"
    champ = _champion_line(res)
    out = [title, "", summary, "",
           "Nothing was promoted: the champion is unchanged, and whether to promote is Kirsten's decision. "
           f"The candidate file is saved next to this report as `{candidate_file}` so it can be read.", "",
           *([champ, ""] if champ else []),
           f"The check replays the champion and the candidate (the champion that {description}) from 5 start dates, using real option "
           "prices. At least 90% of trades must be real-priced, and the candidate must win from 3 of 5 start dates "
           "and hold up over the last 6 months.", "",
           "| Start date | Champion return | Candidate return | Champion worst dip | Candidate worst dip | "
           "Champion real-priced | Candidate real-priced | Result |", "|" + " --- |" * 8]
    for s in starts:
        if s.get("error"):
            out.append(f"| start day +{s.get('offset')} | n/a | n/a | n/a | n/a | n/a | n/a | "
                       f"could not run: {s['error']} |")
            continue
        c, k = s.get("challenger") or {}, s.get("champion") or {}
        date = (s.get("period") or ["start day +%s" % s.get("offset")])[0]
        result = "passed" if s.get("passed") else "failed: " + (_why(s.get("failed") or []) or "see the data file")
        out.append(f"| {date} | {_pct(k.get('total_return'))} | {_pct(c.get('total_return'))} | "
                   f"{_dip(k.get('max_drawdown'))} | {_dip(c.get('max_drawdown'))} | "
                   f"{_share(s.get('champion_pricing'))} | {_share(s.get('challenger_pricing'))} | {result} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the page-view rule through the official promotion check")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args(argv)
    if not INPUT.exists() or pd.read_csv(INPUT).empty:
        msg = ("The page-views table (research/results/crowd_attention.csv) is missing or empty. "
               "Run the loader first: `python -m research.crowd_attention`. Then run this study again.")
        print(msg)
        return 0
    spikes = spike_public_dates(pd.read_csv(INPUT))
    key = json.loads(CHAMPION_JSON.read_text())["model_key"]
    code = build_candidate((CHALLENGER_DIR / f"{key}.py").read_text(), spikes)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "attention_gate_candidate.py"
    path.write_text(code)
    if a.build_only:
        print(f"Candidate written to {path}")
        return 0
    res = gate_check.check(path, a.source)
    (OUT_DIR / "attention_gate.md").write_text(build_report(res))
    print(f"Report written to {OUT_DIR / 'attention_gate.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
