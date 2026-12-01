"""Switcher data: the day-by-day money curves the Switcher page (agent/switcher.py, docs/switcher.html) mixes.

Every "book" is a value of $100,000 traded every day from the first day of real option prices (2 Jan 2024):
  - versions (v9, v11 ... the champion): their official replays on real prices, used as BASES (or as growth
    candidates: an old version can fill a new version's gap),
  - growth candidates: the crazy ideas, run non-stop over the whole time on real option prices
    (thread "Build a flexible gap-filling switcher", 1 Dec 2026),
  - cash.
On a switched day the page uses that book's % move for the day, as if its book had been running all along.

Add or replace a book (CSV with a date column and a value column, from 2 Jan 2024):

    python -m research.switcher add --id c69 --kind idea --name "#69 pricey far calls" --short "#69" \
        --description "Plain-English description" --curve path/to/curve.csv [--trades 308 --real-share 0.997]

Only money curves are saved (no option prices), so the file is safe for the public repo.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

FILE = Path(__file__).resolve().parent / "results" / "switcher.json"
ABOUT = ("Money curves for the Switcher: each book trades every day from 2 Jan 2024 on real option prices. "
         "The page switches between them; on a switched day it uses that book's % move for the day.")


def load(path: Path = FILE) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {"about": ABOUT, "from": "2024-01-02", "books": []}


def read_curve(path: Path) -> list[list]:
    """[[date, value], ...] from a CSV whose first column is the date and second the value."""
    with open(path) as f:
        rows = list(csv.reader(f))
    out = []
    for r in rows[1:]:
        if len(r) >= 2 and r[0] and r[1]:
            out.append([r[0][:10], round(float(r[1]), 2)])
    return out


def add(data: dict, book: dict) -> dict:
    """Add or replace a book (matched by id), keeping the others in order."""
    books = [b for b in data.get("books", []) if b.get("id") != book["id"]]
    return {**data, "books": books + [book]}


def ideas_end(data: dict) -> str | None:
    """The last day every idea book has a value (the end of the saved option prices)."""
    ends = [b["curve"][-1][0] for b in data.get("books", []) if b.get("kind") == "idea" and b.get("curve")]
    return min(ends) if ends else None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    for k in ("id", "name", "short", "description", "curve"):
        a.add_argument("--" + k, required=True)
    a.add_argument("--kind", choices=("version", "idea", "cash"), default="idea")
    a.add_argument("--source", default="")
    a.add_argument("--trades", type=int, default=None)
    a.add_argument("--real-share", type=float, default=None, help="share of the book's trades on real prices")
    args = p.parse_args(argv)
    book = {"id": args.id, "kind": args.kind, "name": args.name, "short": args.short,
            "description": args.description, "source": args.source, "trades": args.trades,
            "real_share": args.real_share, "curve": read_curve(Path(args.curve))}
    data = add(load(), book)
    data["ideas_end"] = ideas_end(data)
    FILE.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"saved {args.id}: {len(book['curve'])} days")


if __name__ == "__main__":
    main()
