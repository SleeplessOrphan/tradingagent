"""Append-only CSV logs in logs/. Committed back to the repo by the workflow,
so they double as the evidence trail for the write-up."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

from .config import LOG_DIR

FILES = {
    "forecasts": ["run_at", "date", "symbol", "p_up", "direction", "confidence", "model", "model_key"],
    "trades": ["run_at", "action", "symbol", "kind", "long_symbol", "short_symbol", "expiry",
               "qty", "price", "order_id", "status", "reason", "structure", "spread_id", "model_key"],
    "balances": ["run_at", "equity", "cash", "last_equity", "day_pnl_pct", "open_positions"],
    "events": ["run_at", "level", "message"],
    "judgements": ["run_at", "symbol", "p_up", "structure", "bullish", "decision", "confidence", "size",
                   "multiplier", "reason", "vendor", "model", "input_tokens", "output_tokens", "cost_usd", "persona"],
    "benchmark": ["run_at", "spy"],
    "skips": ["run_at", "date", "symbol", "p_up", "model_key", "stage", "reason"],
    # real option prices next to the backtest's assumed price (agent/fills.py)
    "fills": ["run_at", "event", "spread_id", "symbol", "structure", "kind", "long_symbol", "short_symbol",
              "long_strike", "short_strike", "expiry", "dte", "spot", "vol20", "quote_mid", "quote_natural",
              "limit", "model_mid", "model_price", "traded", "fill", "qty", "model_key"],
    # kill switch and health checks before new entries (agent/health.py)
    "health": ["run_at", "mode", "status", "blocked", "checks", "reasons"],
    # watch-only buy-sell gap check at entry (agent/gapwatch.py); never changes a trade
    # days the champion stood aside on purpose (v11: Google "stock market crash" searches 2x usual), Kirsten 30 Nov
    "stand_aside": ["run_at", "date", "model_key", "rule", "reading", "threshold", "symbols", "would_have_p_up"],
    "gapwatch": ["run_at", "date", "symbol", "contract", "structure", "mid", "natural", "gap", "normal_gap",
                 "history", "would_skip", "model_key"],
}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


DIR = LOG_DIR   # the second paper account switches this to logs/account2


def append(kind: str, row: dict, log_dir: Path | None = None) -> None:
    log_dir = log_dir or DIR
    cols = FILES[kind]
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{kind}.csv"
    new = not path.exists()
    if not new:  # keep an older file's columns so rows stay aligned
        with path.open() as fh:
            header = next(csv.reader(fh), None)
        cols = header or cols
        new = header is None
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({"run_at": now_iso(), **row})


def event(message: str, level: str = "info", log_dir: Path | None = None) -> None:
    print(f"[{level}] {message}")
    append("events", {"level": level, "message": message}, log_dir)
