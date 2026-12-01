"""Practice-week scorecard: is the program working as designed, not only is it making money?

Built every night (trade.yml) from the logs of the three accounts and the simulated tracks, from the
practice-week start (shadow.START). Five parts, each with a plain verdict (ok / check / problem):

  1. System health      every scheduled run happened; errors and warnings; positions file and Alpaca agree
  2. Orders             submitted, filled, partly filled, not filled; how far fills were from the limit price
  3. Signals            the live forecast vs the simulation's forecast for the same day and stock
  4. Entries and prices the trades the live account opened vs the trades the simulation opened; live option
                        price vs the simulated estimate
  5. Forecasts          how often the direction was right so far, and the calibration verdict

    python -m agent.scorecard
"""
from __future__ import annotations

import csv
import json
from datetime import date, datetime, timezone
from pathlib import Path

from .config import LOG_DIR, SCORE_DIR

OUT = SCORE_DIR / "scorecard.json"
ACCOUNTS = {"Account 1 (champion)": LOG_DIR, "Account 2 (champion + AI check)": LOG_DIR / "account2",
            "Account 3 (champion at 5%, no brakes)": LOG_DIR / "account3"}
RUNS_PER_DAY = 6          # trade.yml: 14:45 entries, 15:50-18:50 hourly checks, 19:30 exits


def _csv(p: Path) -> list[dict]:
    try:
        with p.open() as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def _json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _since(rows: list[dict], start: str, key: str = "run_at") -> list[dict]:
    return [r for r in rows if (r.get(key) or "")[:10] >= start]


def _trading_days(start: str, end: date) -> list[str]:
    import numpy as np
    from .events import holidays

    days = np.arange(np.datetime64(start), np.datetime64(end) + 1, dtype="datetime64[D]")
    hol = set(holidays().tolist())
    return [str(d) for d in days if np.is_busday(d) and d.astype(object) not in hol]


def health(log_dir: Path, start: str, today: date) -> dict:
    ev = _since(_csv(log_dir / "events.csv"), start)
    days = _trading_days(start, today)
    finished = {}
    for e in ev:
        if (e.get("message") or "").startswith("run finished") and "dry-run" not in e.get("message", ""):
            finished[e["run_at"][:10]] = finished.get(e["run_at"][:10], 0) + 1
    missing = [d for d in days if finished.get(d, 0) == 0]
    errors = [e for e in ev if e.get("level") == "error"]
    warns = [e for e in ev if e.get("level") == "warn"]
    adopted = [e for e in ev if "picked up untracked" in (e.get("message") or "")]
    status = "problem" if missing or errors else ("check" if warns or adopted else "ok")
    return {"status": status, "trading_days": len(days), "days_with_runs": len(days) - len(missing),
            "runs": sum(finished.values()), "expected_runs": len(days) * RUNS_PER_DAY, "missing_days": missing,
            "errors": len(errors), "warnings": len(warns), "positions_recovered": len(adopted),
            "last_errors": [f"{e['run_at'][:16]} {e['message'][:160]}" for e in errors[-3:]]}


def orders(log_dir: Path, start: str) -> dict:
    tr = _since(_csv(log_dir / "trades.csv"), start)
    count = lambda a: sum(1 for t in tr if t.get("action") == a)  # noqa: E731
    sub, filled = count("open"), count("filled")
    part, unfilled = count("partly filled"), count("not filled")
    closes, closed = count("close"), count("closed")
    status = "ok" if not unfilled and not part else "check"
    return {"status": status if sub else "waiting", "entries_sent": sub, "filled": filled, "partly_filled": part,
            "not_filled": unfilled, "closes_sent": closes, "closed": closed, "blocked_by_limits": count("blocked")}


def signals(log_dir: Path, sim: dict, start: str) -> dict:
    live = {(r["date"][:10], r["symbol"]): float(r["p_up"]) for r in _csv(log_dir / "forecasts.csv")
            if r.get("date", "")[:10] >= start and r.get("p_up")}
    simf = {(f["date"], f["symbol"]): f["p_up"] for f in sim.get("forecasts") or []}
    both = [(live[k], simf[k]) for k in live if k in simf]
    if not both:
        return {"status": "waiting", "matched": 0}
    same = sum((a >= 0.5) == (b >= 0.5) for a, b in both) / len(both)
    diff = sum(abs(a - b) for a, b in both) / len(both)
    return {"status": "ok" if same >= 0.9 and diff < 0.03 else ("check" if same >= 0.75 else "problem"),
            "matched": len(both), "same_direction": round(same, 3), "mean_abs_diff": round(diff, 4)}


def entries(log_dir: Path, sim: dict, start: str) -> dict:
    live = {}
    for t in _since(_csv(log_dir / "trades.csv"), start):
        if t.get("action") == "open":
            live[(t["run_at"][:10], t["symbol"])] = float(t.get("price") or 0)
    simt = {(t["date"], t["symbol"]): t["price"] for t in sim.get("entries") or [] if t["date"] >= start}
    if not live and not simt:
        return {"status": "waiting", "live": 0, "simulated": 0}
    match = [k for k in live if k in simt]
    ratio = [live[k] / simt[k] for k in match if simt[k]]
    avg = sum(ratio) / len(ratio) if ratio else None
    share = len(match) / max(len(live), len(simt))
    status = "ok" if share >= 0.8 and (avg is None or 0.8 <= avg <= 1.25) else ("check" if share >= 0.5 else "problem")
    return {"status": status, "live": len(live), "simulated": len(simt), "same_day_and_stock": len(match),
            "only_live": sorted(f"{d} {s}" for d, s in live if (d, s) not in simt)[:8],
            "only_simulated": sorted(f"{d} {s}" for d, s in simt if (d, s) not in live)[:8],
            "live_price_vs_simulated": None if avg is None else round(avg, 3)}


def forecasts(key: str, calib: dict) -> dict:
    c = calib.get(key) or {}
    n = c.get("n") or 0
    if not n:
        return {"status": "waiting", "checked": 0, "verdict": c.get("verdict") or "Needs 5 trading days per forecast."}
    right = sum(b.get("n", 0) * b.get("actual", 0) if b.get("claimed", 0.5) >= 0.5 else b.get("n", 0) * (1 - b.get("actual", 0))
                for b in c.get("bands") or [])
    return {"status": "ok" if right / n >= 0.5 else "check", "checked": n, "right": round(right / n, 3),
            "verdict": c.get("verdict")}


def build(score_dir: Path = SCORE_DIR, today: date | None = None) -> dict:
    from .shadow import SITOUT_TRACK, START

    today = today or date.today()
    sh = _json(score_dir / "shadow.json", {})
    sim = next((t for t in sh.get("tracks", []) if t.get("id") != SITOUT_TRACK   # the champion's own track, not the practice one
                and (t.get("entries") is not None or t.get("forecasts") is not None)), {})
    calib = _json(score_dir / "calibration.json", {})
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "start": START, "accounts": []}
    for i, (name, d) in enumerate(ACCOUNTS.items()):
        out["accounts"].append({
            "name": name,
            "health": health(d, START, today) if today.isoformat() >= START else {"status": "waiting"},
            "orders": orders(d, START),
            "signals": signals(d, sim, START),
            "entries": entries(d, sim, START),
            "forecasts": forecasts("live" if i == 0 else f"live_account{i + 1}", calib),
        })
    return out


def main(argv=None) -> int:
    out = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=str))
    for a in out["accounts"]:
        print(a["name"], {k: v.get("status") for k, v in a.items() if isinstance(v, dict)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
