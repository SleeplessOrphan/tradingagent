"""Research: one plain-English page with every signal test's verdict side by side (aims A6 and A2).

Reads the JSON files that research.signal_test.compare saved in research/results/ and writes
research/results/signal_verdicts.md (and .json). It only reads saved results: no backtest, no network.

    python -m research.signal_verdicts [--results-dir DIR] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
ORDER = {"keep": 0, "needs more data": 1, "drop": 2}

# Friendlier names for the study families we know; anything else falls back to its file name without underscores.
FAMILIES = {
    "fed_days": "Fed days",
    "attention_signal": "Wikipedia views",
    "jumpy_switch": "Jumpy pause",
    "politician_signal": "Congress trades",
    "insider_signal": "Insider buying",
    "policy_news": "Policy news",
    "trump_posts": "Trump posts",
}


def readable(name: str) -> str:
    for prefix, label in FAMILIES.items():
        if name == prefix:
            return label
        if name.startswith(prefix + "_"):
            return f"{label}: {name[len(prefix) + 1:].replace('_', ' ')}"
    text = name.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def _is_number(x) -> bool:
    # NaN or infinity means a broken result file, so it counts as a missing number.
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _load(path: Path) -> dict | None:
    """A signal test result, or None for anything else (other studies, broken files)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not {"name", "verdict", "rows"} <= data.keys():
        return None
    rows = data["rows"]
    if not isinstance(data["name"], str) or not isinstance(data["verdict"], str) or not isinstance(rows, list) or not rows:
        return None
    if not all(isinstance(r, dict) and _is_number(r.get("plain_return")) and _is_number(r.get("signal_return"))
               for r in rows):
        return None
    return data


def _link(report: Path, page_dir: Path) -> str:
    """The report's path as seen from the page's folder, so the link works wherever the page is written."""
    return Path(os.path.relpath(report.resolve(), page_dir.resolve())).as_posix()


MARK = "older champion, worth re-running"


def _today_champion() -> str | None:
    try:
        from research.signal_test import champion_file
        return champion_file()[0]
    except Exception:   # no readable champion: then nothing can be shown as current
        return None


def summarise(data: dict, path: Path, page_dir: Path, today: str | None = None) -> dict:
    version = data.get("champion_version")
    version = version.strip() if isinstance(version, str) and version.strip() else None
    rows = data["rows"]
    wins = sum(1 for r in rows if r["signal_return"] > r["plain_return"])   # a tie is not a win, as in decide()
    change = sum(r["signal_return"] - r["plain_return"] for r in rows) / len(rows) * 100
    # The same runs research.signal_test.decide checks: plain and with-signal, from every start date.
    shares = [r.get(k) for r in rows for k in ("plain_real_share", "signal_real_share")]
    known = [s for s in shares if _is_number(s)]
    return {"name": data["name"], "label": readable(data["name"]), "verdict": data["verdict"],
            "reason": data.get("reason", ""), "champion_version": version,
            "champion_model_key": data.get("champion_model_key"), "generated_at": data.get("generated_at"),
            "older_champion": version is None or version != today, "wins": wins, "starts": len(rows),
            "avg_change_pp": round(change, 4), "lowest_real_share": min(known) if known else None,
            "missing_real_share": len(known) < len(shares), "report": _link(path.with_suffix(".md"), page_dir),
            "report_exists": path.with_suffix(".md").exists()}


def collect(results_dir: Path, page_dir: Path, skip: Path | None = None) -> list[dict]:
    out = []
    today = _today_champion()
    for path in sorted(Path(results_dir).glob("*.json")):
        if skip is not None and path.resolve() == skip.resolve():
            continue
        data = _load(path)
        if data is not None:
            out.append(summarise(data, path, page_dir, today))
    return sorted(out, key=lambda s: (ORDER.get(s["verdict"].lower(), len(ORDER)), s["label"].lower()))


# Phrases that mean a study could not run because its input is missing, most telling first. A report that says
# "must run first" names the fix, so that sentence is the best reason to show.
WAITING_PHRASES = ("must run first", "not there yet", "could not reach", "no trades were saved",
                   "no rows were saved")


def collect_waiting(results_dir: Path, page_dir: Path, tested: list[dict], skip: tuple[Path, ...] = ()) -> list[dict]:
    """Reports with no finished signal test whose text says their data is missing."""
    done = {s["report"] for s in tested}
    skipped = {p.resolve() for p in skip}
    out = []
    for path in sorted(Path(results_dir).glob("*.md")):
        if path.resolve() in skipped or _link(path, page_dir) in done:
            continue
        try:
            text = " ".join(path.read_text(encoding="utf-8").split())
        except OSError:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", text)
        reason = next((sen for ph in WAITING_PHRASES for sen in sentences if ph in sen.lower()), None)
        if reason is not None:
            out.append({"name": path.stem, "label": readable(path.stem), "reason": reason,
                        "report": _link(path, page_dir)})
    return out


def _share_text(s: dict) -> str:
    if s["lowest_real_share"] is None:
        return "not recorded"
    text = f"{s['lowest_real_share'] * 100:.1f}%"
    if s["lowest_real_share"] < 0.9:
        text += " (below 90%)"
    return text + " (some runs not recorded)" if s["missing_real_share"] else text


def _tested_text(s: dict) -> str:
    text = (s["champion_version"] or "not recorded").replace("|", "/")
    return f"{text} ({MARK})" if s["older_champion"] else text


def _change_text(pp: float) -> str:
    # A change that rounds to zero reads better as a plain 0.0 than as "+0.0" or "-0.0".
    text = f"{pp:+.1f}"
    return "0.0" if float(text) == 0 else text


def _starts_text(signals: list[dict]) -> str:
    # Use the real number of runs, so the summary always agrees with the table.
    counts = sorted({s["starts"] for s in signals})
    if len(counts) == 1:
        return f"{counts[0]} start date" + ("" if counts[0] == 1 else "s")
    return f"{counts[0]} to {counts[-1]} start dates"


def _waiting_section(waiting: list[dict]) -> list[str]:
    out = ["", "## Waiting for data", ""]
    if not waiting:
        return out + ["No tests are waiting for data right now."]
    out += ["These ideas have not been tested yet because the data they need is missing.", "",
            "| Test | Why it is waiting | Report |", "| --- | --- | --- |"]
    # The link text is not "report" so that only verdict-table rows contain "[report]".
    for w in waiting:
        out.append(f"| {w['label'].replace('|', '/')} | {w['reason'].replace('|', '/')} | [open it]({w['report']}) |")
    return out


def page(signals: list[dict], waiting: list[dict] = ()) -> str:
    out = ["# Signal verdicts so far", ""]
    w = len(waiting)
    if not signals:
        out += ["No signals have been tested yet. When a signal test saves its results in the results folder, "
                f"its verdict will appear here, and {w} test{' is' if w == 1 else 's are'} waiting for data.", ""]
        return "\n".join(out + _waiting_section(waiting)) + "\n"
    n = len(signals)
    kept = sum(1 for s in signals if s["verdict"].lower() == "keep")
    tested = f"{n} signal{'s have' if n != 1 else ' has'} been tested"
    kept_text = "none of them was kept" if kept == 0 else f"{kept} of them {'was' if kept == 1 else 'were'} kept"
    older = sum(1 for s in signals if s["older_champion"])
    older_text = ("no verdicts were measured against an older champion or one not recorded" if older == 0 else
                  f"{older} verdict{' was' if older == 1 else 's were'} measured against an older champion "
                  "or one not recorded")
    out += [f"So far {tested} against the plain champion, and {kept_text} "
            f"({w} more test{' is' if w == 1 else 's are'} waiting for data); {older_text}. "
            f"Each one traded with and without the signal from {_starts_text(signals)}, and it is only kept if it "
            "clearly helps using real option prices.", "",
            "**What the verdicts mean:** keep = the signal helped and can be used; needs more data = not clear yet, "
            "so it waits for more or better prices; drop = the signal did not help and is set aside.", "",
            "\"Average change\" is the signal's return minus the plain champion's return, averaged over the start "
            "dates, in percentage points (pp): -2.0 means 2 points lower, for example 10% instead of 12%. "
            "\"Lowest real-priced share\" is the smallest share of trades priced from real option prices in any of "
            "its runs; 90% or more is needed for a result to count as real.", "",
            "| Signal | Verdict | Tested against | Start dates won | Average change (pp) | Lowest real-priced share "
            "| Report |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for s in signals:
        # A "|" would split the table cell, so swap it for "/" in every free-text cell.
        label, verdict = s["label"].replace("|", "/"), s["verdict"].replace("|", "/")
        dates = "start date" if s["starts"] == 1 else "start dates"
        out.append(f"| {label} | {verdict} | {_tested_text(s)} | won from {s['wins']} of {s['starts']} {dates} | "
                   f"{_change_text(s['avg_change_pp'])} | {_share_text(s)} | [report]({s['report']})"
                   + ("" if s["report_exists"] else " (not saved yet)") + " |")
    return "\n".join(out + _waiting_section(waiting)) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write one page with every saved signal test's verdict")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "signal_verdicts.md")
    a = ap.parse_args(argv)
    out_json = a.out.with_suffix(".json")
    signals = collect(a.results_dir, a.out.parent, skip=out_json)   # never read our own JSON back in
    a.out.parent.mkdir(parents=True, exist_ok=True)
    waiting = collect_waiting(a.results_dir, a.out.parent, signals, skip=(a.out, out_json))
    a.out.write_text(page(signals, waiting), encoding="utf-8")
    kept = sum(1 for s in signals if s["verdict"].lower() == "keep")
    out_json.write_text(json.dumps({"tested": len(signals), "kept": kept, "signals": signals,
                                "waiting": waiting}, indent=1),
                        encoding="utf-8")
    print(f"{len(signals)} signal(s) tested, {kept} kept, {len(waiting)} waiting for data: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
