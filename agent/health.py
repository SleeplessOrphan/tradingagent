"""Kill switch and health checks (robustness point 5).

Before any NEW trade is opened, run_daily asks `entry_check`. If something looks wrong, no new trades are
opened in that run. Exits (profit takes, stops, hold limits) always keep running: blocking a close is never
safer than making it. The checks:

  - pause:      a file state/PAUSE exists (Kirsten's manual off switch: create it on GitHub to stop new trades,
                delete it to resume);
  - failures:   the last FAILED_RUNS_LIMIT real runs of this account all ended in "run failed";
  - stale data: the latest daily bar is too old, or too many stocks had to be dropped for stale data;
  - forecasts:  the model gave no usable forecast at all (none, or all NaN / outside 0-1). A bad forecast for
                one stock only skips that stock (run_daily drops it), the others still trade. Exactly 50% is
                allowed: it is how a model says "no view";
  - mismatch:   the positions file and Alpaca disagreed this run in a way the run could NOT fix (an untracked
                short leg or an unreadable symbol), or an entry order is still unfilled from an earlier day.
                Differences the run fixes itself (an untracked long option it picks up and manages, or fewer
                contracts held than the file said) are logged as warnings and do not block new trades;
  - account:    Alpaca reports no equity.

Each check is re-run every time, so the switch clears itself once the problem is gone (no stuck state to
reset by hand), except the PAUSE file. Every result is logged to logs/health.csv and the latest one per
account to state/health.json. `python -m agent.health --alert` (run by trade.yml after the accounts) opens or
updates one GitHub issue when an account is blocked or a run failed, so GitHub emails Kirsten.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

from . import log
from . import config
from .config import LOG_DIR

FAILED_RUNS_LIMIT = 2        # this many failed runs in a row block new trades
MAX_BAR_AGE_DAYS = 5         # calendar days: Friday's bar on a Tuesday after a holiday Monday is 4
MAX_STALE_SHARE = 0.5        # block if more than half the watchlist had stale data
ALERT_TITLE = "Trading agent alert"

# Problems found during this run (reconcile appends to them). Cleared at the start of each run.
RUN_ISSUES: list[str] = []   # not fixed: block new trades
RUN_FIXED: list[str] = []    # fixed in this run (logged, shown in the health record, do not block)


def note(issue: str, fixed: bool = False) -> None:
    (RUN_FIXED if fixed else RUN_ISSUES).append(issue)


def reset() -> None:
    RUN_ISSUES.clear()
    RUN_FIXED.clear()


@dataclass
class Health:
    blocked: bool = False
    reasons: list[str] = field(default_factory=list)
    checks: dict = field(default_factory=dict)

    def fail(self, name: str, reason: str) -> None:
        self.checks[name] = False
        self.blocked = True
        self.reasons.append(reason)

    def ok(self, name: str) -> None:
        self.checks.setdefault(name, True)

    @property
    def status(self) -> str:
        return "blocked" if self.blocked else "ok"


def paused(state_dir: Path | None = None) -> bool:
    from . import portfolio
    d = state_dir or portfolio.PATH.parent
    return (d / "PAUSE").exists() or (config.STATE_DIR / "PAUSE").exists()


def recent_run_results(log_dir: Path) -> list[str]:
    """'ok' / 'failed' for each real (not dry) run in this account's events log, oldest first."""
    out = []
    try:
        with (log_dir / "events.csv").open() as fh:
            for r in csv.DictReader(fh):
                m = r.get("message") or ""
                if "dry-run" in m:
                    continue
                if m.startswith("run finished"):
                    out.append("ok")
                elif m.startswith("run failed"):
                    out.append("failed")
    except OSError:
        pass
    return out


def check_runs(h: Health, log_dir: Path) -> None:
    last = recent_run_results(log_dir)[-FAILED_RUNS_LIMIT:]
    if len(last) == FAILED_RUNS_LIMIT and all(x == "failed" for x in last):
        h.fail("recent_runs", f"the last {FAILED_RUNS_LIMIT} runs of this account failed")
    else:
        h.ok("recent_runs")


def check_issues(h: Health) -> None:
    if RUN_FIXED:
        h.checks["positions_fixed"] = "; ".join(RUN_FIXED)[:300]
    if RUN_ISSUES:
        h.fail("positions_match", "positions file and Alpaca disagree: " + "; ".join(RUN_ISSUES)[:300])
    else:
        h.ok("positions_match")


def check_account(h: Health, acct) -> None:
    eq = getattr(acct, "equity", None)
    if not eq or not math.isfinite(float(eq)) or float(eq) <= 0:
        h.fail("account", f"Alpaca reported no usable equity ({eq})")
    else:
        h.ok("account")


def check_pending(h: Health, spreads, today: date) -> None:
    old = [s for s in spreads if s.status == "pending" and s.opened_on and s.opened_on < today.isoformat()]
    if old:
        h.fail("orders_settled", f"{len(old)} entry order(s) from an earlier day still not settled "
                                 f"({', '.join(s.symbol for s in old[:4])})")
    else:
        h.ok("orders_settled")


def check_data(h: Health, last_bar, today: date, stale: int, total: int) -> None:
    try:
        age = (today - last_bar.date()).days if hasattr(last_bar, "date") else (today - last_bar).days
    except Exception:
        age = None
    if age is None or age > MAX_BAR_AGE_DAYS:
        h.fail("fresh_data", f"the latest price bar is {age} days old (limit {MAX_BAR_AGE_DAYS})")
    elif total and stale / total > MAX_STALE_SHARE:
        h.fail("fresh_data", f"{stale} of {total} stocks had stale prices")
    else:
        h.ok("fresh_data")


def usable(fc) -> bool:
    p = getattr(fc, "p_up", None)
    try:
        return p is not None and math.isfinite(p) and 0 <= p <= 1
    except TypeError:
        return False


def check_forecasts(h: Health, fcs) -> None:
    """Blocks only when NO forecast is usable. Bad ones for single stocks are dropped by run_daily."""
    fcs = list(fcs or [])
    good = [f for f in fcs if usable(f)]
    if not good:
        h.fail("forecasts", f"the model gave {len(good)} usable forecasts out of {len(fcs)}")
    else:
        h.ok("forecasts")
        if len(good) < len(fcs):
            h.checks["forecasts_dropped"] = ", ".join(str(getattr(f, "symbol", "?")) for f in fcs if not usable(f))


def before_forecasts(acct, spreads, today: date, log_dir: Path | None = None) -> Health:
    """Checks that need no prices (run before the model is loaded)."""
    h = Health()
    if paused():
        h.fail("pause", "paused by hand (state/PAUSE exists): delete that file to resume")
    else:
        h.ok("pause")
    check_runs(h, log_dir or log.DIR)
    from . import guard
    if guard.stopped_today(_account_name(), today):
        h.fail("daily_loss_guard", f"the daily loss guard fired today (down {guard.config.GUARD.stop_pct:.0%}): "
                                   "no new trades until tomorrow")
    else:
        h.ok("daily_loss_guard")
    check_issues(h)
    check_account(h, acct)
    check_pending(h, spreads, today)
    return h


def after_forecasts(h: Health, fcs, last_bar, today: date, stale: int, total: int) -> Health:
    check_data(h, last_bar, today, stale, total)
    check_forecasts(h, fcs)
    return h


def record(h: Health, mode: str, account: str | None = None) -> None:
    """Log the result and keep the latest per account in state/health.json. Never raises."""
    try:
        log.append("health", {"mode": mode, "status": h.status, "blocked": int(h.blocked),
                              "checks": json.dumps(h.checks), "reasons": " | ".join(h.reasons)})
        if h.blocked:
            log.event("KILL SWITCH: no new trades this run: " + " | ".join(h.reasons), "error")
        path = config.STATE_DIR / "health.json"
        cur = {}
        try:
            cur = json.loads(path.read_text())
        except (OSError, ValueError):
            pass
        cur[account or _account_name()] = {"at": log.now_iso(), "mode": mode, "status": h.status,
                                           "checks": h.checks, "reasons": h.reasons}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cur, indent=1))
    except Exception as exc:
        print(f"[warn] health record failed: {exc!r}")


def _account_name() -> str:
    d = Path(log.DIR)
    return d.name if d.name.startswith("account") else "account1"


# ---------------------------------------------------------------- alerts

def _since(rows, start_iso):
    return [r for r in rows if (r.get("run_at") or "") >= start_iso]


def problems_since(start_iso: str, log_dirs: dict[str, Path] | None = None) -> list[str]:
    """Plain-English list of what went wrong in runs that started at or after `start_iso`."""
    log_dirs = log_dirs or {"Account 1": LOG_DIR, "Account 2": LOG_DIR / "account2", "Account 3": LOG_DIR / "account3"}
    out = []
    for name, d in log_dirs.items():
        try:
            with (d / "events.csv").open() as fh:
                ev = _since(list(csv.DictReader(fh)), start_iso)
        except OSError:
            continue
        for e in ev:
            m = e.get("message") or ""
            if m.startswith(("KILL SWITCH", "run failed", "DAILY LOSS GUARD")):
                out.append(f"{name}: {m[:300]}")
    return out


def alert(problems: list[str], run_url: str = "") -> str:
    """Open (or comment on) one GitHub issue so GitHub emails the repo owner. Needs `gh` and GITHUB_TOKEN."""
    if not problems:
        return "nothing to report"
    body = ("The trading agent stopped opening new trades or a run failed. Exits keep running.\n\n"
            + "\n".join(f"- {p}" for p in problems)
            + (f"\n\nRun: {run_url}" if run_url else "")
            + "\n\nWhat to do: open the run above to see the error. The block clears by itself once the problem "
              "is gone. To stop new trades by hand, add a file named `state/PAUSE`; delete it to resume.")
    try:
        found = subprocess.run(["gh", "issue", "list", "--state", "open", "--search", f"in:title {ALERT_TITLE}",
                                "--json", "number,title"], capture_output=True, text=True, timeout=60)
        issues = [i for i in json.loads(found.stdout or "[]") if i.get("title") == ALERT_TITLE]
        if issues:
            subprocess.run(["gh", "issue", "comment", str(issues[0]["number"]), "--body", body],
                           check=True, timeout=60)
            return f"commented on issue #{issues[0]['number']}"
        subprocess.run(["gh", "issue", "create", "--title", ALERT_TITLE, "--body", body], check=True, timeout=60)
        return "opened an issue"
    except Exception as exc:
        return f"could not alert: {exc!r}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Health alerts")
    ap.add_argument("--alert", action="store_true", help="open/update a GitHub issue for problems in this run")
    ap.add_argument("--since", default=os.getenv("RUN_STARTED_AT", ""),
                    help="ISO time the workflow run started (only problems after it count)")
    a = ap.parse_args(argv)
    since = a.since or datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    probs = problems_since(since)
    print("\n".join(probs) or "all healthy")
    if a.alert:
        url = ""
        if os.getenv("GITHUB_SERVER_URL") and os.getenv("GITHUB_RUN_ID"):
            url = f"{os.getenv('GITHUB_SERVER_URL')}/{os.getenv('GITHUB_REPOSITORY')}/actions/runs/{os.getenv('GITHUB_RUN_ID')}"
        print(alert(probs, url))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
