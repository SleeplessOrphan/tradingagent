"""Magic 8 Ball: hindsight "perfect switching" candidates for the dashboard.

A candidate is the current version (v11) everywhere, except inside the stretches where v11 lost money, where it
switches to another idea. The stretches were picked by Kirsten with hindsight (30 Nov 2026), so every candidate is
a "what if we had known" number, not something the program can trade yet: it needs a rule that spots the
stretches in advance.

The dashboard (agent/dashboard.py, section "Magic 8 Ball") reads research/results/magic8.json. To add a candidate,
save its day-by-day value of $100,000 (a CSV with a date column and a value column, from 2 Jan 2024) and run:

    python -m research.magic8 add --id my_idea --name "v11 + #52 three loners" --short "v11 + #52" \
        --inside "#52 three loners" --description "Plain-English description" --curve path/to/curve.csv

Only the money curve is saved (no option prices), so the file is safe for the public repo.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

FILE = Path(__file__).resolve().parent / "results" / "magic8.json"


def load(path: Path = FILE) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {"stretches": [], "candidates": []}


def read_curve(path: Path) -> list[list]:
    """[[date, value], ...] from a CSV whose first column is the date and second the value."""
    with open(path) as f:
        rows = list(csv.reader(f))
    out = []
    for r in rows[1:]:
        if len(r) >= 2 and r[0] and r[1]:
            out.append([r[0][:10], round(float(r[1]), 2)])
    return out


def add(data: dict, cand: dict) -> dict:
    """Add or replace a candidate (matched by id), keeping the others in order."""
    cands = [c for c in data.get("candidates", []) if c.get("id") != cand["id"]]
    return {**data, "candidates": cands + [cand]}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    for k in ("id", "name", "short", "inside", "description", "curve"):
        a.add_argument("--" + k, required=True)
    a.add_argument("--base", default="v11", help="the version used outside the stretches")
    a.add_argument("--source", default="")
    a.add_argument("--real-share", type=float, default=None, help="share of the switched-in trades on real prices")
    args = p.parse_args(argv)
    cand = {"id": args.id, "name": args.name, "short": args.short, "base": args.base, "inside": args.inside,
            "description": args.description, "source": args.source, "real_share": args.real_share,
            "curve": read_curve(Path(args.curve))}
    FILE.write_text(json.dumps(add(load(), cand), indent=1) + "\n")
    print(f"saved {args.id}: {len(cand['curve'])} days")


if __name__ == "__main__":
    main()
