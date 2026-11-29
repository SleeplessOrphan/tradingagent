"""Quarterly blocks: every version's last 3 years cut into 3-month blocks, each judged on its own.

Kirsten (29 Nov 2026): "broken down within the past 3 years as quarterly blocks. Each block should be viewed
independently on the amount it won and lost in that block ... a starting amount, a completion amount, the amount
gained or lost, and the percentage from the starting position, categorised as jumpy, smooth or flat."

Each block runs from the last close before the quarter to the last close inside it (the latest block may be
partly over). The kind of block is set by the S&P 500 (SPY) alone, so it is the same for every version:
  jumpy  - the S&P's daily moves in the block work out at JUMPY_VOL a year or more (the calm limit used for
           "quiet" days), or it fell JUMPY_DIP or more from a high inside the block
  flat   - not jumpy, and the S&P ended the block less than FLAT_MOVE up or down
  smooth - not jumpy, and the S&P moved more than that: a steady climb (or slide)

Only saved money-over-time records are read (versions_*.json, champion_backtest/); nothing is re-simulated.
A line counts as real-priced only if its run really priced trades from real option bars; others say "estimated".
Run: python -m agent.quarter_blocks  (writes scores/quarter_blocks.json; the dashboard also builds it itself)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SCORE_DIR

JUMPY_VOL = 0.15
JUMPY_DIP = 0.08
FLAT_MOVE = 0.03
# research files read, first one wins when a line appears twice; each names the regimes file holding its pricing
SOURCES = ("versions_packv9_3y.json", "versions_switch.json", "versions_quietslots.json", "versions.json")


def _series(points) -> pd.Series:
    s = pd.Series({pd.Timestamp(d): float(v) for d, v in points or []}, dtype=float)
    return s.sort_index()


def _read(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _real(pricing: dict | None) -> bool:
    p = pricing or {}
    return p.get("option_prices") == "real" and bool(p.get("trades_real_priced"))


def quarters(index: pd.DatetimeIndex) -> list[pd.Period]:
    """Every whole or part quarter after the first one in the record (the first quarter is the warm-up)."""
    if len(index) == 0:
        return []
    return list(pd.period_range(index[0].to_period("Q") + 1, index[-1].to_period("Q"), freq="Q"))


def block(s: pd.Series, q: pd.Period) -> dict | None:
    before = s[s.index < q.start_time]
    inside = s[(s.index >= q.start_time) & (s.index <= q.end_time)]
    if before.empty or inside.empty:
        return None
    start, end = float(before.iloc[-1]), float(inside.iloc[-1])
    return {"start": round(start, 2), "end": round(end, 2), "change": round(end - start, 2),
            "pct": round(end / start - 1, 5) if start else None}


def kind(spy: pd.Series, q: pd.Period) -> dict:
    before = spy[spy.index < q.start_time]
    inside = spy[(spy.index >= q.start_time) & (spy.index <= q.end_time)]
    path = pd.concat([before.iloc[-1:], inside])
    move = float(path.iloc[-1] / path.iloc[0] - 1)
    vol = float(path.pct_change().std() * np.sqrt(252)) if len(path) > 2 else 0.0
    dip = float((path / path.cummax() - 1).min())
    k = "jumpy" if vol >= JUMPY_VOL or dip <= -JUMPY_DIP else ("flat" if abs(move) < FLAT_MOVE else "smooth")
    return {"kind": k, "spy_pct": round(move, 5), "spy_vol": round(vol, 4), "spy_dip": round(dip, 4)}


def build(score_dir: Path = SCORE_DIR) -> dict:
    bench = score_dir / "champion_backtest" / "benchmark.csv"
    if not bench.exists():
        return {}
    b = pd.read_csv(bench, parse_dates=["date"]).set_index("date")
    spy = b["spy_buy_and_hold"].astype(float).sort_index()
    qs = quarters(spy.index)
    lines, seen = [], set()

    champ = _read(score_dir / "champion.json", {})
    eq = score_dir / "champion_backtest" / "equity.csv"
    if eq.exists():
        c = pd.read_csv(eq, parse_dates=["date"]).set_index("date")["equity"].astype(float)
        v = champ.get("champion") or "current"
        lines.append({"id": v, "name": f"{v}: the version trading now", "real": _real(champ.get("pricing")), "s": c})
        seen.add(v)
    for f in SOURCES:
        d = _read(score_dir / f, {})
        reg = _read(score_dir / f.replace("versions", "regimes"), {})
        pricing = {r.get("id"): r.get("pricing") for r in reg.get("results", []) if isinstance(r, dict)}
        file_real = _real(reg.get("pricing")) or any(_real(p) for p in pricing.values())
        for v in d.get("versions", []):
            vid = v.get("id")
            if not vid or vid in seen:
                continue
            seen.add(vid)
            real = _real(pricing[vid]) if pricing.get(vid) else file_real
            lines.append({"id": vid, "name": v.get("name") or vid, "real": real, "s": _series(v.get("curve"))})
    lines.append({"id": "spy", "name": "S&P 500 (SPY), bought and held", "real": True, "s": spy, "spy": True})

    kinds = {str(q): kind(spy, q) for q in qs}
    out = []
    for ln in lines:
        rows = []
        for q in qs:
            bl = block(ln["s"], q)
            if bl:
                rows.append({"quarter": str(q), **kinds[str(q)], **bl})
        if not rows:
            continue
        by = {}
        for k in ("flat", "smooth", "jumpy"):
            rk = [r for r in rows if r["kind"] == k]
            by[k] = {"blocks": len(rk), "won": sum(r["change"] > 0 for r in rk),
                     "change": round(sum(r["change"] for r in rk), 2), "pct": round(sum(r["pct"] or 0 for r in rk), 5)}
        out.append({"id": ln["id"], "name": ln["name"], "real": ln["real"], "spy": bool(ln.get("spy")),
                    "blocks": rows, "by_kind": by})
    return {"rule": {"jumpy_vol": JUMPY_VOL, "jumpy_dip": JUMPY_DIP, "flat_move": FLAT_MOVE},
            "quarters": [{"quarter": q, **k} for q, k in kinds.items()], "lines": out}


def main() -> None:
    d = build()
    (SCORE_DIR / "quarter_blocks.json").write_text(json.dumps(d, indent=1))
    print(f"{len(d.get('lines', []))} lines, {len(d.get('quarters', []))} blocks")


if __name__ == "__main__":
    main()
