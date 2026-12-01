"""Daily loss guard: stay inside the contest's 5% max daily loss (Kirsten, 2026-11-29; review after the contest).

When an account is down config.GUARD.stop_pct (4%) on the day against yesterday's close:
  - no new trades for the rest of the day (risk.daily_loss_hit and the health check), and
  - every open position is closed, biggest losers first (closing them first protects the most).
Nothing else changes: there is no cap on open risk, so normal days trade exactly as before.

It runs in two places:
  - every trading run (run_daily, at 14:45, hourly and 19:30 UTC) before the normal exits;
  - its own workflow, guard.yml, every 15 minutes while the market is open (`python -m agent.guard`).
The 15-minute check writes only its own files, and only when it fires (state/guard/, logs/guard/), so it never clashes with a trading
run's commit. It reads the positions file to close each spread as one order and records the close orders;
the next trading run picks them up (apply_closes) and follows them to the fill as usual.
Every account with keys is guarded, so account 2 stays a copy of account 1 down to the stop.

    python -m agent.guard            # all accounts with keys
    python -m agent.guard --dry-run  # say what it would do
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path

from . import config, log

ACCOUNTS = {1: ("", "account1"), 2: ("_2", "account2"), 3: ("_3", "account3")}
# Account 3 trades the champion at 5% per trade with no brakes (agent/run_daily.py NO_BRAKES_ACCOUNT), so the
# 15-minute check leaves it alone. Accounts 1 and 2 are always guarded.
NO_GUARD = {3}


def day_change(acct) -> float | None:
    last = getattr(acct, "last_equity", 0) or 0
    return (float(acct.equity) / float(last) - 1) if last > 0 else None


def triggered(acct) -> bool:
    ch = day_change(acct)
    return ch is not None and ch <= -config.GUARD.stop_pct


def _intraday_pl(broker) -> dict[str, float]:
    """{option symbol: today's unrealised P&L in dollars} (missing = 0)."""
    try:
        out = {}
        for p in broker.trading.get_all_positions():
            v = getattr(p, "unrealized_intraday_pl", None)
            if v is None:
                v = getattr(p, "unrealized_pl", None)
            out[p.symbol] = float(v or 0)
        return out
    except Exception:
        return {}


def losers_first(spreads, pl: dict[str, float]) -> list:
    """Open spreads, the one losing most today first."""
    def loss(s):
        return pl.get(s.long_symbol, 0.0) + (pl.get(s.short_symbol, 0.0) if s.short_symbol else 0.0)
    return sorted([s for s in spreads if s.status == "open"], key=loss)


def flatten(broker, spreads, today: date, dry_run: bool, why: str) -> list[dict]:
    """Close every open spread, biggest losers first. Returns what was sent. One failure does not stop the rest."""
    from .run_daily import _row

    sent = []
    pl = _intraday_pl(broker) if hasattr(broker, "trading") else {}
    for s in losers_first(spreads, pl):
        if dry_run:
            log.event(f"[dry-run] daily loss guard would close {s.symbol} ({s.id})")
            continue
        try:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
            oid = broker.close_spread(s.long_symbol, s.short_symbol, s.qty, f"guard-{s.id}-{stamp}")
            s.status, s.close_order_id, s.close_reason = "closing", oid, "daily loss guard"
            sent.append({"spread_id": s.id, "symbol": s.symbol, "order_id": oid,
                         "pl_today": round(pl.get(s.long_symbol, 0.0) + pl.get(s.short_symbol, 0.0), 2)})
            log.append("trades", {**_row(s), "action": "close", "order_id": oid, "status": "submitted",
                                  "reason": f"daily loss guard: {why}"})
        except Exception as exc:
            log.event(f"daily loss guard could not close {s.symbol} ({s.id}): {exc!r}", "error")
    return sent


# ---------------------------------------------------------------- the 15-minute check's own files

def guard_file(name: str) -> Path:
    return config.STATE_DIR / "guard" / f"{name}.json"


def read(name: str) -> dict:
    try:
        return json.loads(guard_file(name).read_text())
    except (OSError, ValueError):
        return {}


def stopped_today(name: str, today: date) -> bool:
    """True if the daily loss guard fired for this account today (either check)."""
    g = read(name)
    if g.get("date") == today.isoformat() and g.get("fired"):
        return True
    from . import portfolio
    marker = portfolio.PATH.with_name("loss_stop.txt")
    return marker.exists() and marker.read_text().strip() == today.isoformat()


def mark_stopped(today: date) -> None:
    """Trading runs record the stop in their own state folder (never in state/guard/)."""
    from . import portfolio
    marker = portfolio.PATH.with_name("loss_stop.txt")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(today.isoformat())


def apply_closes(spreads, name: str, today: date) -> int:
    """A trading run adopts the close orders the 15-minute check sent today, so it follows them to the fill."""
    g = read(name)
    if g.get("date") != today.isoformat():
        return 0
    by_id = {c["spread_id"]: c for c in g.get("closes", []) if c.get("order_id")}
    n = 0
    for s in spreads:
        c = by_id.get(s.id)
        if c and s.status == "open" and s.close_order_id != c["order_id"]:
            s.status, s.close_order_id, s.close_reason = "closing", c["order_id"], "daily loss guard"
            n += 1
    return n


def check_account(n: int, today: date, dry_run: bool = False) -> dict:
    """The 15-minute check for one account. Reads positions.json but never writes it."""
    from . import health, portfolio
    from .broker import AlpacaBroker
    from .run_daily import reconcile

    suffix, name = ACCOUNTS[n]
    if n in NO_GUARD:
        return {"account": name, "skipped": "no brakes account (Kirsten, 1 Dec 2026)"}
    key, secret = os.getenv("ALPACA_API_KEY" + suffix), os.getenv("ALPACA_SECRET_KEY" + suffix)
    if not (key and secret):
        return {"account": name, "skipped": "no keys"}
    log.DIR = config.LOG_DIR / "guard" / name   # this check's own log folder
    portfolio.PATH = config.STATE_DIR / ("positions.json" if n == 1 else f"{name}/positions.json")
    broker = AlpacaBroker(key, secret)
    if not broker.market_open():
        return {"account": name, "skipped": "market closed"}
    acct = broker.account()
    ch = day_change(acct)
    g = read(name)
    if g.get("date") != today.isoformat():
        g = {"date": today.isoformat(), "fired": False, "closes": []}
    g.update(last_check=log.now_iso(), equity=acct.equity, last_equity=acct.last_equity,
             day_change=None if ch is None else round(ch, 5))
    out = {"account": name, "day_change": g["day_change"], "fired": False, "closed": 0}
    if triggered(acct):
        health.reset()
        spreads = portfolio.load()
        reconcile(broker, spreads, today)          # in memory only: learn fills and untracked legs
        already = {c["spread_id"] for c in g.get("closes", [])}
        todo = [s for s in spreads if s.status == "open" and s.id not in already]
        why = f"down {-ch:.1%} today (stop at {config.GUARD.stop_pct:.0%})"
        if todo:
            log.event(f"DAILY LOSS GUARD ({name}): {why}; closing {len(todo)} position(s), biggest losers first", "error")
        sent = flatten(broker, todo, today, dry_run, why)
        g["fired"] = True
        g.setdefault("fired_at", log.now_iso())
        g["closes"] = g.get("closes", []) + sent
        out.update(fired=True, closed=len(sent))
    # write (and so commit) only when the guard acts: a quiet check leaves no trace, to keep the repo small
    if out["fired"] and not dry_run:
        p = guard_file(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(g, indent=1, default=str))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="15-minute daily loss guard")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--alert", action="store_true", help="open/update the GitHub alert issue when the guard fires")
    a = ap.parse_args(argv)
    today = date.today()
    results, problems = [], []
    for n in ACCOUNTS:
        try:
            r = check_account(n, today, a.dry_run)
        except Exception as exc:
            r = {"account": ACCOUNTS[n][1], "error": repr(exc)}
            problems.append(f"{ACCOUNTS[n][1]}: the 15-minute loss check failed: {exc!r}"[:300])
        results.append(r)
        if r.get("fired") and r.get("closed"):
            problems.append(f"{r['account']}: DAILY LOSS GUARD fired at {r['day_change']:.1%} on the day; "
                            f"closed {r['closed']} position(s), no new trades today")
        print(r)
    if a.alert and problems:
        from .health import alert
        print(alert(problems))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
