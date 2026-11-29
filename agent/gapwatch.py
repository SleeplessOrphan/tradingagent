"""Watch-only check of the option's buy-sell gap at entry (Kirsten, 29 Nov 2026: practice week first).

Every time the agent looks up the option it is about to buy, this records the gap between the buying price
(ask) and the selling price (bid), as a share of the middle price, next to that stock's normal gap. It marks the
trade "would skip" when the gap is unusually wide: more than WIDE_MULTIPLE times the stock's normal gap AND
more than MIN_GAP. It NEVER changes a trade: run_daily ignores the answer. After practice week the log
(logs/gapwatch.csv) shows how often the rule would have acted and how those trades went, so Kirsten can decide
whether to switch skipping on for the contest.

Why: on real 2024-26 option prices, v9's entries on contracts that barely traded that day (a stand-in for a
wide gap, since free data has no past quotes) lost on average, but the backtest result was mixed
(research branch gap-skip-research, scores/real_options_thin_*).

    python -m agent.gapwatch          # summary of what the rule would have done
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

from . import log

WIDE_MULTIPLE = 2.0      # "unusual" = more than twice the stock's normal gap ...
MIN_GAP = 0.15           # ... and more than 15% of the option's middle price
HISTORY = 40             # the normal gap is the median of the last 40 looked-up quotes for that stock
MIN_HISTORY = 5          # until then, use the starting values below
# starting normal gaps (median gap on ~35-day calls near the money, liquidity check of 29 Nov 2026, free feed)
START_GAP = {"QQQ": 0.026, "AAPL": 0.127, "MSFT": 0.124, "NVDA": 0.020, "SPY": 0.026}
DEFAULT_GAP = 0.10


def gap_of(mid: float, natural: float) -> float | None:
    """Full buy-sell gap as a share of the middle price (natural is the far side: ask for a bought option)."""
    try:
        mid, natural = float(mid), float(natural)
    except (TypeError, ValueError):
        return None
    if not mid > 0:
        return None
    return abs(natural - mid) * 2 / mid


def _history(symbol: str, log_dir: Path | None = None) -> list[float]:
    path = (log_dir or log.DIR) / "gapwatch.csv"
    if not path.exists():
        return []
    try:
        with path.open() as f:
            rows = [r for r in csv.DictReader(f) if r.get("symbol") == symbol and r.get("gap")]
        return [float(r["gap"]) for r in rows][-HISTORY:]
    except (OSError, ValueError):
        return []


def normal_gap(symbol: str, log_dir: Path | None = None) -> tuple[float, int]:
    h = _history(symbol, log_dir)
    if len(h) >= MIN_HISTORY:
        return statistics.median(h), len(h)
    return START_GAP.get(symbol, DEFAULT_GAP), len(h)


def would_skip(gap: float | None, normal: float) -> bool:
    return gap is not None and gap > WIDE_MULTIPLE * normal and gap > MIN_GAP


def record(q, symbol: str, day, model_key: str = "", log_dir: Path | None = None) -> bool | None:
    """Log the gap of quote `q` (a broker.SpreadQuote). Returns the would-skip verdict, for logging only.
    Never raises, and the caller must not act on the answer (watch-only)."""
    try:
        gap = gap_of(q.mid, q.natural)
        normal, n = normal_gap(symbol, log_dir)
        verdict = would_skip(gap, normal)
        log.append("gapwatch", {"date": str(day), "symbol": symbol, "contract": q.long_symbol, "structure": q.structure,
                                "mid": round(float(q.mid), 4), "natural": round(float(q.natural), 4),
                                "gap": None if gap is None else round(gap, 4), "normal_gap": round(normal, 4),
                                "history": n, "would_skip": int(verdict), "model_key": model_key}, log_dir)
        if verdict:
            log.event(f"gap watch: {symbol} {q.long_symbol} gap {gap:.0%} vs normal {normal:.0%} "
                      "(would skip; watch-only, trade not changed)", "info")
        return verdict
    except Exception as exc:  # noqa: BLE001 - a logging helper must never stop a trade
        try:
            log.event(f"gap watch failed: {exc!r}", "warn")
        except Exception:  # noqa: BLE001
            pass
        return None


def summary(log_dir: Path | None = None) -> dict:
    path = (log_dir or log.DIR) / "gapwatch.csv"
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    out = {"looked_up": len(rows), "would_skip": sum(r.get("would_skip") == "1" for r in rows), "by_symbol": {}}
    for r in rows:
        s = out["by_symbol"].setdefault(r["symbol"], {"looked_up": 0, "would_skip": 0, "gaps": []})
        s["looked_up"] += 1
        s["would_skip"] += r.get("would_skip") == "1"
        if r.get("gap"):
            s["gaps"].append(float(r["gap"]))
    for s in out["by_symbol"].values():
        g = s.pop("gaps")
        s["median_gap"] = round(statistics.median(g), 4) if g else None
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=1))
