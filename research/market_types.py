"""Labelled list of smooth, flat and jumpy quarters since 2024, and how each tried technique did in each kind.

Reuses agent.quarter_blocks (its rules and saved-curve reading are not copied). Only lines priced from real
option prices are shown; estimated ones are left out and counted.
Run: python -m research.market_types
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from agent import quarter_blocks as qb
from agent.config import SCORE_DIR

OUT_MD = Path(__file__).parent / "results" / "market_types.md"
OUT_JSON = Path(__file__).parent / "results" / "market_types.json"
KINDS = ("smooth", "flat", "jumpy")
FIRST = "2024Q1"


def _money(x: float) -> str:
    sign = "+" if x >= 0 else "-"
    return sign + "$" + format(abs(x), ",.0f")


def _first_day(score_dir: Path):
    try:
        b = pd.read_csv(Path(score_dir) / "champion_backtest" / "benchmark.csv", parse_dates=["date"])
        return b["date"].min()
    except (OSError, ValueError, KeyError):
        return None


def _build_with_first_quarter(score_dir: Path) -> dict:
    """qb.build() treats the first quarter on record as warm-up. The real S&P record starts on 2 Jan 2024, so
    that would drop 2024 Q1. Here the first quarter is kept, measured from its first close instead of the close
    before it. quarter_blocks itself is not changed; the two hooks are put back straight after."""
    orig_q, orig_b = qb.quarters, qb.block
    first = _first_day(score_dir)

    def quarters(index):
        if len(index) == 0:
            return []
        return list(pd.period_range(index[0].to_period("Q"), index[-1].to_period("Q"), freq="Q"))

    def block(s, q):
        r = orig_b(s, q)
        if r is not None:
            return r
        inside = s[(s.index >= q.start_time) & (s.index <= q.end_time)]
        # Only the S&P's own first quarter, and only for lines that start with it. A version that begins
        # part-way through a quarter did not play that quarter, as quarter_blocks says.
        if first is None or q != first.to_period("Q") or inside.empty or s.index[0] > first:
            return None
        start, end = float(inside.iloc[0]), float(inside.iloc[-1])
        return {"start": round(start, 2), "end": round(end, 2), "change": round(end - start, 2),
                "pct": round(end / start - 1, 5) if start else None}

    qb.quarters, qb.block = quarters, block
    try:
        return qb.build(score_dir)
    finally:
        qb.quarters, qb.block = orig_q, orig_b


def _last_day(score_dir: Path):
    try:
        b = pd.read_csv(Path(score_dir) / "champion_backtest" / "benchmark.csv", parse_dates=["date"])
        return b["date"].max()
    except (OSError, ValueError, KeyError):
        return None


def build(score_dir: Path = SCORE_DIR, out_md: Path = OUT_MD, out_json: Path = OUT_JSON) -> dict:
    src = _build_with_first_quarter(Path(score_dir))
    last = _last_day(score_dir)
    quarters = [q for q in src.get("quarters", []) if q["quarter"] >= FIRST]
    wanted = {q["quarter"] for q in quarters}
    tables = {k: [] for k in KINDS}
    left_out = 0
    for ln in src.get("lines", []):
        if not ln["spy"] and not ln["real"]:
            left_out += 1
            continue
        for k in KINDS:
            rows = [r for r in ln["blocks"] if r["quarter"] in wanted and r["kind"] == k]
            tables[k].append({"id": ln["id"], "name": ln["name"], "quarters_played": len(rows),
                              "quarters_won": sum(r["change"] > 0 for r in rows),
                              "change": round(sum(r["change"] for r in rows), 2), "spy": ln["spy"]})
    rule = {"jumpy_vol": qb.JUMPY_VOL, "jumpy_dip": qb.JUMPY_DIP, "flat_move": qb.FLAT_MOVE}
    for q in quarters:
        end = pd.Period(q["quarter"], freq="Q").end_time.normalize()
        q["partial"] = bool(last is not None and last < end - pd.Timedelta(days=4))
    data = {"rule": rule, "quarters": quarters, "left_out": left_out, "tables": tables}
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(data, indent=1))
    Path(out_md).write_text(_report(data))
    return data


def _report(d: dict) -> str:
    r, qs = d["rule"], d["quarters"]
    n = {k: sum(q["kind"] == k for q in qs) for k in KINDS}
    summary = (f"Since January 2024 there have been {len(qs)} quarters: {n['smooth']} smooth, {n['flat']} flat "
               f"and {n['jumpy']} jumpy, each labelled by how the S&P 500 behaved. "
               "The tables below show how each technique already tried on real option prices did in each kind "
               "of quarter.")
    out = ["# Smooth, flat and jumpy quarters since 2024", "", summary,
           "", "## Part 1: the quarters", "",
           f"- **Jumpy:** the S&P's daily moves add up to {r['jumpy_vol']:.0%} a year or more, "
           f"or it fell {r['jumpy_dip']:.0%} or more from a high inside the quarter.",
           f"- **Flat:** not jumpy, and the S&P ended the quarter less than {r['flat_move']:.0%} up or down.",
           "- **Smooth:** not jumpy, and the S&P moved more than that, a steady climb or slide.", "",
           "| Quarter | Label | S&P move | Jumpiness (yearly volatility) | Biggest fall from a high |",
           "| --- | --- | --- | --- | --- |"]
    for q in qs:
        part = " (part-finished)" if q.get("partial") else ""
        out.append(f"| {q['quarter']}{part} | {q['kind']} | {q['spy_pct']:+.1%} | {q['spy_vol']:.1%} | {q['spy_dip']:.1%} |")
    out += ["", "A quarter marked part-finished is still running, so its label and money are so far only. "
            "Each quarter is measured from the last close before it; 2024 Q1 has no earlier close in the "
            "record, so it is measured from its first close."]
    out += ["", "## Part 2: how each technique did in each kind", ""]
    lo = d["left_out"]
    if lo:
        out.append(f"{lo} estimated line(s) were left out; only lines priced from real option prices are shown.")
    else:
        out.append("No estimated lines were left out; every line shown is priced from real option prices.")
    for k in KINDS:
        out += ["", f"### {k.capitalize()} quarters", "",
                "| Version | Name | Quarters won | Total gain or loss |", "| --- | --- | --- | --- |"]
        if not any(row["quarters_played"] for row in d["tables"][k]):
            out.append("| - | no quarters of this kind | - | - |")
            continue
        for row in d["tables"][k]:
            tag = f"{row['name']} (reference)" if row["spy"] else row["name"]
            if not row["quarters_played"]:
                out.append(f"| {row['id']} | {tag} | no quarters of this kind | - |")
                continue
            out.append(f"| {row['id']} | {tag} | {row['quarters_won']} of {row['quarters_played']} "
                       f"| {_money(row['change'])} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", default=str(SCORE_DIR))
    p.add_argument("--out-md", default=str(OUT_MD))
    p.add_argument("--out-json", default=str(OUT_JSON))
    a = p.parse_args(argv)
    d = build(Path(a.scores), Path(a.out_md), Path(a.out_json))
    print(f"{len(d['quarters'])} quarters, {d['left_out']} estimated lines left out")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
