"""Skim profits into the S&P (research, "core and satellite"; no AI calls).

At the end of every month that made a profit, a share of that month's profit (10%, 25%, 50% or 100%;
nothing in a losing month) leaves the trading account and buys SPY, which is then simply held. The
trading account keeps betting the same percentage, but of its smaller balance. Run for the current
version at 2%, 3% and 5% per trade. Writes scores/skim.json for the dashboard.

    python -m agent.skim --source auto
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT, SCORE_DIR, TRAIN_UNIVERSE, WATCHLIST

OUT = SCORE_DIR / "skim.json"
SIZES = {"2": 0.02, "3": 0.03, "5": 0.05}     # % of the account at risk per trade
RATES = [0.0, 0.10, 0.25, 0.50, 1.0]          # share of each month's profit moved into SPY


def _dip(curve: list) -> float | None:
    peak, dip = None, 0.0
    for _, v in curve or []:
        peak = v if peak is None else max(peak, v)
        dip = min(dip, v / peak - 1)
    return round(dip, 5) if curve else None


def run(source: str = "auto", years: float | None = None, workers: int = 4) -> dict:
    from .data import load_prices
    from .events import prefetch_earnings
    from .improve.loop import _subprocess_env
    from .regimes import BASE, VERSIONS

    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    from .config import BACKTEST
    prices = load_prices(universe, years=(years or BACKTEST.years) + BACKTEST.warmup_years, source=source)
    if source != "synthetic":
        prefetch_earnings(list(prices))
    jobs = {f"{size}_{int(rate * 100)}": {"kind": "skim", "file": VERSIONS[BASE][1], "size": size, "rate": rate,
                                          "strategy": {"risk_per_trade_pct": pct}, "skim": rate or None,
                                          "name": f"{size}% per trade, " + (f"skim {int(rate * 100)}%" if rate else "no skim")}
            for size, pct in SIZES.items() for rate in RATES}
    with tempfile.TemporaryDirectory() as tmp:
        pfile = Path(tmp) / "prices.pkl"
        pfile.write_bytes(pickle.dumps(prices))

        def child(item):
            key, job = item
            jf, o = Path(tmp) / f"{key}.job.json", Path(tmp) / f"{key}.json"
            jf.write_text(json.dumps(job))
            cmd = [sys.executable, "-m", "agent.regimes", "--worker", "--job", str(jf), "--prices", str(pfile), "--out", str(o)]
            if years:
                cmd += ["--years", str(years)]
            p = subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=3 * 3600)
            return key, {**job, **(json.loads(o.read_text()) if o.exists() else {"error": (p.stderr or "no output")[-500:]})}

        results = dict(ThreadPoolExecutor(workers).map(child, jobs.items()))
    rows = []
    for key, r in results.items():
        curve = r.get("curve") or []
        sk = r.get("skim") or {}
        rows.append({"id": key, "size": r["size"], "rate": r["rate"], "name": r["name"], "error": r.get("error"),
                     "final": curve[-1][1] if curve else None, "worst_dip": _dip(curve),
                     "skimmed": sk.get("skimmed", 0.0), "pot_end": sk.get("pot_end", 0.0),
                     "agent_end": sk.get("agent_end", curve[-1][1] if curve else None),
                     "curve": curve[::2] + curve[-1:]})
    spy = []
    ref = next((r for r in results.values() if r.get("curve")), None)
    if ref and "SPY" in prices:
        import pandas as pd
        c = prices["SPY"]["close"].astype(float)
        c.index = pd.DatetimeIndex(c.index).tz_localize(None) if getattr(c.index, "tz", None) else pd.DatetimeIndex(c.index)
        start = pd.Timestamp(ref["curve"][0][0])
        c = c[c.index >= start]
        spy = [[str(d.date()), round(100_000 * v / c.iloc[0], 2)] for d, v in c.items()]
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "base": BASE,
           "sizes": list(SIZES), "rates": RATES, "rows": rows,
           "spy": {"curve": spy[::2] + spy[-1:], "final": spy[-1][1] if spy else None, "worst_dip": _dip(spy)}}
    OUT.write_text(json.dumps(out, default=str))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Skim monthly profits into SPY")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    r = run(a.source, a.years)
    for x in r["rows"]:
        print(x["id"], x["final"], x["worst_dip"], x["skimmed"], x.get("error") or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
