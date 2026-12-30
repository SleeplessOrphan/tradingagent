#!/usr/bin/env python3
"""Decides, in about a second, whether a workflow run has anything to do (Kirsten, 30 Dec 2026: cut Actions minutes).

GitHub often starts scheduled runs hours late, after the US market has closed. Those runs used to install
everything, find nothing to do and commit. This check stops them first. It only ever stops runs that GitHub's
own timer started: a run started by hand, or by a backup, always goes ahead. Anything unexpected also goes
ahead: running for nothing is cheap, missing a real run is not. Standard library only (runs before pip install).

    run_gate.py trade|guard|chains|improve      prints go=true|false (and nightly=true|false for trade)
Env: EVENT (github.event_name), SCHEDULE (github.event.schedule), REPORTS ("true" = build the nightly reports now)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
NY = ZoneInfo("America/New_York")
NIGHTLY_CRON = "30 19 * * 1-5"      # trade.yml's last run of the day: always runs, however late, for the nightly reports
NIGHTLY_FROM_UTC = 20               # runs started by hand build the nightly reports only from 20:00 UTC (the 20:52 backup)
# A few minutes wider than the session. Holidays and early closes still pass, and the broker's clock stops them.
SESSION = (dt.time(9, 25), dt.time(16, 5))
# Same slots as research/chain_snapshot.py
SLOTS = {"open": (dt.time(9, 30), dt.time(11, 0)), "mid": (dt.time(12, 0), dt.time(14, 0)),
         "close": (dt.time(15, 30), dt.time(16, 0))}


def session_open(now: dt.datetime) -> bool:
    ny = now.astimezone(NY)
    return ny.weekday() < 5 and SESSION[0] <= ny.time() < SESSION[1]


def chains_go(now: dt.datetime, root: Path = ROOT) -> bool:
    ny = now.astimezone(NY)
    slot = next((s for s, (lo, hi) in SLOTS.items() if lo <= ny.time() < hi), None)
    if ny.weekday() > 4 or slot is None:
        return False
    return not (root / "data/vendor/option_chains" / f"{ny.date().isoformat()}_{slot}.csv.gz.enc").exists()


def improve_go(now: dt.datetime, root: Path = ROOT, cap: float | None = None) -> bool:
    """False only if the last attempt already stopped on this month's AI budget and that budget hasn't changed."""
    last = json.loads((root / "scores/attempts.jsonl").read_text().strip().splitlines()[-1])
    month = now.astimezone(dt.timezone.utc).strftime("%Y-%m")
    if last.get("outcome") != "skipped_budget" or not str(last.get("started_at", "")).startswith(month):
        return True
    if cap is None:
        sys.path.insert(0, str(root))
        from agent.improve.history import month_cap
        cap = month_cap(month)
    return f"${cap:g} monthly budget" not in (last.get("reason") or "")


def decide(kind: str, event: str, schedule: str, now: dt.datetime, reports: bool = False, root: Path = ROOT) -> dict:
    scheduled = event == "schedule"
    go = True
    if scheduled:
        if kind == "trade":
            go = schedule == NIGHTLY_CRON or session_open(now)
        elif kind == "guard":
            go = session_open(now)
        elif kind == "chains":
            go = chains_go(now, root)
        elif kind == "improve":
            go = improve_go(now, root)
    out = {"go": go}
    if kind == "trade":
        late = now.astimezone(dt.timezone.utc).hour >= NIGHTLY_FROM_UTC
        out["nightly"] = schedule == NIGHTLY_CRON if scheduled else (reports or late)
    return out


def main() -> int:
    kind = sys.argv[1]
    try:
        out = decide(kind, os.environ.get("EVENT", ""), os.environ.get("SCHEDULE", ""),
                     dt.datetime.now(dt.timezone.utc), os.environ.get("REPORTS") == "true")
    except Exception as exc:  # never let the check itself stop a run
        print(f"::warning::run gate failed ({exc!r}): running as normal", file=sys.stderr)
        out = {"go": True, **({"nightly": True} if kind == "trade" else {})}
    if not out["go"]:
        print("::notice::Nothing to do (market closed, already saved, or AI budget used): stopped early to save minutes",
              file=sys.stderr)
    for k, v in out.items():
        print(f"{k}={'true' if v else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
