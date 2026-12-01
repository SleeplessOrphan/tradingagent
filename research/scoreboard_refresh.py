"""Research: replay only the promoted versions missing from the saved five-start-date file, then rebuild the scoreboard.

    python -m research.scoreboard_refresh --source auto
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research import multi_start, scoreboard


def missing_versions(saved: Path) -> list[str]:
    try:
        have = {r.get("id") for r in json.loads(saved.read_text()).get("results", [])}
    except (OSError, ValueError):
        have = set()
    return [k for k, _ in multi_start.promoted_versions() if k not in have]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--out", type=Path, default=multi_start.OUT, help="the saved replay file")
    ap.add_argument("--champion", type=Path, default=scoreboard.CHAMPION)
    ap.add_argument("--out-md", type=Path, default=scoreboard.OUT_MD)
    ap.add_argument("--out-json", type=Path, default=scoreboard.OUT_JSON)
    ap.add_argument("--wide", type=Path, default=scoreboard.WIDE)
    a = ap.parse_args(argv)

    todo = missing_versions(a.out)
    if todo:
        print(f"Replaying {', '.join(todo)} from the 5 start dates; the versions already saved are left alone.")
        multi_start.run(a.source, a.years, todo, a.out, keep_existing=True)
    else:
        print("Every promoted version is already replayed, so nothing new was run; only the scoreboard is rebuilt.")
    return scoreboard.main(["--input", str(a.out), "--champion", str(a.champion), "--wide", str(a.wide),
                            "--out-md", str(a.out_md), "--out-json", str(a.out_json)])


if __name__ == "__main__":
    raise SystemExit(main())
