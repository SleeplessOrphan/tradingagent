"""Account 1's daily trade plan, which account 2 copies (state/plans/YYYY-MM-DD.json).

Account 2 must be an exact clone of account 1, so that the AI Judge is scored on its decisions alone.
Instead of running v8 again (a refit, fresh prices and a fresh option lookup a few minutes later, which can
give a different signal or contract), account 2 reads this plan and may only:
  - trade a contract on today's plan, on the same day, at the plan's limit price;
  - change the number of contracts (the plan's count x the Judge's size, then the contest limits).
No plan (account 1 failed) means account 2 does not trade that day either.

The plan carries a fingerprint (SHA-256 of its contents) that goes into the Judge's ledger, plus the code
version, so account 2 refuses a plan that was changed or made by different code.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path


class PlanError(RuntimeError):
    pass


def plan_dir() -> Path:
    from . import config
    return config.STATE_DIR / "plans"


def code_version() -> str:
    sha = os.getenv("GITHUB_SHA")
    if sha:
        return sha
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).resolve().parent.parent).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def fingerprint(body: dict) -> str:
    b = {k: v for k, v in body.items() if k != "fingerprint"}
    return hashlib.sha256(json.dumps(b, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def write(day: date, entries: list[dict], complete: bool, dry_run: bool, note: str = "") -> dict:
    body = {"date": day.isoformat(), "made_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "code_version": code_version(), "dry_run": dry_run, "complete": complete, "note": note,
            "entries": entries}
    body["fingerprint"] = fingerprint(body)
    p = plan_dir() / f"{day.isoformat()}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(body, indent=2, default=str))
    return body


def load(day: date) -> dict | None:
    """Today's plan, or None if account 1 made none. Raises PlanError if it was altered."""
    p = plan_dir() / f"{day.isoformat()}.json"
    if not p.exists():
        return None
    body = json.loads(p.read_text())
    if body.get("fingerprint") != fingerprint(body):
        raise PlanError("the trade plan's fingerprint does not match its contents (it was changed after account 1 wrote it)")
    return body


def sized_qty(plan_qty: int, size: float) -> int:
    """Contracts for a Judge size: the plan's count x size, rounded to the nearest whole contract
    (halves round up). Any size above 0 keeps at least 1 contract; size 0 = no trade."""
    if size <= 0 or plan_qty <= 0:
        return 0
    return max(1, int(math.floor(plan_qty * size + 0.5)))
