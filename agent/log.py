"""Append-only CSV logs in logs/. Committed back to the repo by the workflow,
so they double as the evidence trail for the write-up."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

from .config import LOG_DIR

FILES = {
    "forecasts": ["run_at", "date", "symbol", "p_up", "direction", "confidence", "model"],
    "trades": ["run_at", "action", "symbol", "kind", "long_symbol", "short_symbol", "expiry",
               "qty", "price", "order_id", "status", "reason"],
    "balances": ["run_at", "equity", "cash", "last_equity", "day_pnl_pct", "open_positions"],
    "events": ["run_at", "level", "message"],
}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def append(kind: str, row: dict, log_dir: Path = LOG_DIR) -> None:
    cols = FILES[kind]
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{kind}.csv"
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({"run_at": now_iso(), **row})


def event(message: str, level: str = "info", log_dir: Path = LOG_DIR) -> None:
    print(f"[{level}] {message}")
    append("events", {"level": level, "message": message}, log_dir)
