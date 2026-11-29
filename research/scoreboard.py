"""Research: a plain-English scoreboard of every version against the S&P 500 (aims A1, A3, A6).

Reads research/results/multi_start.json (made by research.multi_start) and the champion's id from
scores/champion.json. Writes research/results/scoreboard.md and scoreboard.json. Nothing is run or priced here.

    python -m research.scoreboard
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.config import ROOT

INPUT = ROOT / "research" / "results" / "multi_start.json"
CHAMPION = ROOT / "scores" / "champion.json"
OUT_MD = ROOT / "research" / "results" / "scoreboard.md"
OUT_JSON = ROOT / "research" / "results" / "scoreboard.json"
TARGET = 2.0       # aim A1: double the S&P 500
REAL_MIN = 0.90    # a start date counts as real at 90% or more real-priced trades


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _champion_id(path: Path) -> str | None:
    try:
        return json.loads(Path(path).read_text()).get("champion")
    except (OSError, ValueError, AttributeError):
        return None


def _key(s: dict):
    return s.get("planned_start") or s.get("start")


def _row(v: dict, champ: dict | None) -> dict:
    starts = v.get("starts") or []
    ok = [s for s in starts if s.get("return") is not None and not s.get("error")]
    avg = _mean([s["return"] for s in ok])
    spy = _mean([s["spy_return"] for s in ok if s.get("spy_return") is not None])
    ratio = avg / spy if avg is not None and spy else None
    dips = [s["worst_dip"] for s in ok if s.get("worst_dip") is not None]
    known = [s["real_share"] for s in starts if s.get("real_share") is not None]
    # Every start date must be known and at 90%+: a failed or unpriced start date means "estimated".
    real = bool(starts) and len(known) == len(starts) and all(x >= REAL_MIN for x in known)
    beat = 0
    if champ is not None and v.get("id") != champ.get("id"):
        theirs = {_key(s): s.get("return") for s in champ.get("starts") or []}
        for s in starts:
            c = theirs.get(_key(s))
            if s.get("return") is not None and c is not None and s["return"] > c:
                beat += 1
    return {"id": v.get("id"), "name": v.get("name"), "avg_return": avg, "spy_return": spy, "ratio": ratio,
            "gap_to_target": None if ratio is None else TARGET - ratio,
            "worst_dip": min(dips) if dips else None, "real_share": _mean(known),
            "label": "real" if real else "estimated",
            "starts": [{"start": s.get("start"), "return": s.get("return"), "error": s.get("error")} for s in starts],
            "beat_champion": beat, "start_count": len(starts)}


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _summary(rows: list[dict]) -> str:
    scored = [r for r in rows if r["ratio"] is not None]
    if not scored:
        return ("There are no finished results to compare yet. Run the five-start-date study first and then rebuild "
                "this scoreboard.")
    # Only "real" results count as proof (A3), so they are preferred; estimated ones are the fallback.
    pool = [r for r in scored if r["label"] == "real"] or scored
    best = min(pool, key=lambda r: abs(r["gap_to_target"]))
    gap = best["gap_to_target"]
    if gap > 0:
        how = f"{gap:.2f} short of the 2.00 target"
    elif gap < 0:
        how = f"{-gap:.2f} past the 2.00 target"
    else:
        how = "exactly on the 2.00 target"
    return (f"{best['id']} is closest to doubling the S&P 500: it made {_pct(best['avg_return'])} on average "
            f"against the S&P's {_pct(best['spy_return'])}, which is {best['ratio']:.2f} times as much. "
            f"That is {how}, and the label next to each version says whether its prices were real.")


def render(rows: list[dict], champion: str | None) -> str:
    out = ["# Scoreboard: every version against the S&P 500", "", _summary(rows), ""]
    n = max((r["start_count"] for r in rows), default=5)
    head = (["Version", "Avg return", "S&P return", "Ratio", "Gap to 2x", "Worst dip", "Real trades", "Label"]
            + [f"Start {i + 1}" for i in range(n)] + ["Beat champion"])
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        gap = "n/a" if r["gap_to_target"] is None else f"{r['gap_to_target']:+.2f}"
        ratio = "n/a" if r["ratio"] is None else f"{r['ratio']:.2f}x"
        per = [("failed" if s["return"] is None else _pct(s["return"])) for s in r["starts"]]
        per += ["n/a"] * (n - len(per))
        tag = " (champion)" if r["id"] == champion else ""
        beat = f"beat the champion from {r['beat_champion']} of {r['start_count']} start dates"
        cells = [f"{r['id']}{tag}", _pct(r["avg_return"]), _pct(r["spy_return"]), ratio, gap,
                 _pct(r["worst_dip"]), _pct(r["real_share"]), r["label"]] + per + [beat]
        out.append("| " + " | ".join(cells) + " |")
    out += ["", "## What the columns mean", "",
            "- **Avg return**: how much money the version made, on average, across the start dates.",
            "- **S&P return**: what the S&P 500 did over those very same days.",
            "- **Ratio**: our return divided by the S&P's. 2.00x means we doubled the S&P, which is the goal.",
            "- **Gap to 2x**: how far the ratio is from 2. A plus sign means still short, a minus sign means past the goal.",
            "- **Worst dip**: the biggest fall from a high point that the version suffered on any start date.",
            "- **Real trades**: the share of trades priced from real option prices, on average.",
            "- **Label**: \"real\" means 90% or more of trades were real-priced on every start date; otherwise "
            "\"estimated\", which does not count as proof.",
            "- **Start 1 to 5**: the return from each of the five January 2024 start dates.",
            "- **Beat champion**: on how many start dates the version did better than the version trading live "
            "(ties do not count)."]
    return "\n".join(out) + "\n"


def build(results_path: Path = INPUT, champion_path: Path = CHAMPION, out_md: Path = OUT_MD,
          out_json: Path = OUT_JSON) -> dict:
    results = json.loads(Path(results_path).read_text()).get("results") or []
    champion = _champion_id(champion_path)
    champ = next((v for v in results if v.get("id") == champion), None)
    rows = [_row(v, champ) for v in results]
    data = {"champion": champion, "target_ratio": TARGET, "rows": rows}
    for p in (out_md, out_json):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text(render(rows, champion))
    Path(out_json).write_text(json.dumps(data, indent=1))
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=INPUT)
    ap.add_argument("--champion", type=Path, default=CHAMPION)
    ap.add_argument("--out-md", type=Path, default=OUT_MD)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    a = ap.parse_args(argv)
    try:
        build(a.input, a.champion, a.out_md, a.out_json)
    except (OSError, ValueError) as e:
        print(f"Could not build the scoreboard: the file {a.input} (from the multi_start study) is missing or "
              f"unreadable. Run `python -m research.multi_start` first. ({type(e).__name__})")
        return 1
    print(f"Wrote {a.out_md} and {a.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
