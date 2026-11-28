"""Tamper-evident decision ledger for the account 2 AI Judge (logs/account2/ledger.jsonl).

One JSON object per line, never edited, only appended:
  kind="decision"  what the Judge saw (the full briefing), each model's raw reply, the size asked for and used
  kind="outcome"   added later when the trade closes: profit at normal size and the value each judge added
  kind="skip"      a planned trade account 2 did not judge (a contest limit, no budget), with the reason

Every line carries `prev` (the previous line's hash) and `hash` (SHA-256 of the line itself without `hash`).
Change one character anywhere and every later hash stops matching, so `verify()` finds the break. The file
is committed to the public repo after every run, which gives a dated copy as well.

    python -m agent.ledger --verify      # exit code 1 if the chain is broken
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


def path() -> Path:
    from . import log

    # account 2 runs with log.DIR = logs/account2; the nightly tools read it from there directly
    return (log.DIR if log.DIR.name == "account2" else log.LOG_DIR / "account2") / "ledger.jsonl"


def _digest(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def read(p: Path | None = None) -> list[dict]:
    p = p or path()
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def head(p: Path | None = None) -> str:
    rows = read(p)
    return rows[-1]["hash"] if rows else GENESIS


def append(kind: str, rec: dict, p: Path | None = None) -> dict:
    p = p or path()
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = read(p)
    out = {"seq": len(rows) + 1, "kind": kind,
           "at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
           **rec, "prev": rows[-1]["hash"] if rows else GENESIS}
    out["hash"] = _digest(out)
    with p.open("a") as fh:
        fh.write(json.dumps(out, sort_keys=True, default=str) + "\n")
    return out


def verify(p: Path | None = None) -> dict:
    """{"ok", "lines", "head", "problem"}: checks every line's own hash and its link to the line before."""
    p = p or path()
    if not p.exists():
        return {"ok": True, "lines": 0, "head": GENESIS, "problem": None}
    prev = GENESIS
    lines = [x for x in p.read_text().splitlines() if x.strip()]
    for i, line in enumerate(lines, 1):
        try:
            rec = json.loads(line)
        except ValueError:
            return {"ok": False, "lines": len(lines), "head": prev, "problem": f"line {i} is not valid JSON"}
        if rec.get("prev") != prev:
            return {"ok": False, "lines": len(lines), "head": prev,
                    "problem": f"line {i} does not link to line {i - 1} (a line was changed, added or removed)"}
        if rec.get("hash") != _digest(rec):
            return {"ok": False, "lines": len(lines), "head": prev, "problem": f"line {i} was edited after it was written"}
        prev = rec["hash"]
    return {"ok": True, "lines": len(lines), "head": prev, "problem": None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--file", type=Path, default=None)
    a = ap.parse_args(argv)
    r = verify(a.file)
    print(json.dumps(r, indent=2))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
