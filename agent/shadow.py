"""Shadow tracks: candidate versions "paper-traded" day by day from a fixed start date, without a broker.

All three Alpaca paper accounts are in use, so candidates Kirsten wants to watch live (e.g. the 60% breadth
rule) run here instead: every night the same simulation as the backtest replays the days since START with
real daily prices, using only what was known on each day (simulated option prices and fills, so the
plain current version runs here too, as the fair comparison). Days after START were never used to design
or choose these versions, so this is a true forward test. Results go to scores/shadow.json and the live chart.

    python -m agent.shadow --source auto
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import ROOT, SCORE_DIR, TRAIN_UNIVERSE, WATCHLIST

START = "2026-11-30"          # first trading day of the forward test
TRACKS = ["v8", "index_qqq_70", "earn_075", "risk3", "risk5", "trend_cut60", "v7"]  # ids from agent/regimes.py, built on BASE
BASE = "v8"                   # the version the add-ons are built on (the current champion)
OUT = SCORE_DIR / "shadow.json"


def run(source: str = "auto", start: str = START, tracks=TRACKS, out: Path = OUT) -> dict:
    from .data import load_prices
    from .events import prefetch_earnings
    from .improve.loop import _subprocess_env
    from . import regimes

    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    prices = load_prices(universe, years=6.0, source=source)
    if source != "synthetic":
        prefetch_earnings(list(prices))
    ref = prices.get("SPY") if "SPY" in prices else next(iter(prices.values()))
    days = [d for d in pd.DatetimeIndex(ref.index) if d >= pd.Timestamp(start)]
    result = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "start": start,
              "days": len(days), "tracks": []}
    if len(days) < 2:
        result["note"] = f"starts on {start}; nothing to show until two trading days have passed"
    else:
        years = len(days) / 252.0
        regimes.BASE = BASE
        all_jobs = regimes.jobs()
        with tempfile.TemporaryDirectory() as tmp:
            pfile = Path(tmp) / "prices.pkl"
            pfile.write_bytes(pickle.dumps(prices))
            for key in tracks:
                job = {**all_jobs[key], "keep_trades": key == BASE}
                jf, o = Path(tmp) / f"{key}.job.json", Path(tmp) / f"{key}.json"
                jf.write_text(json.dumps(job))
                p = subprocess.run([sys.executable, "-m", "agent.regimes", "--worker", "--job", str(jf),
                                    "--prices", str(pfile), "--out", str(o), "--years", str(years), "--windows", "1"],
                                   cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=3600)
                r = json.loads(o.read_text()) if o.exists() else {"error": (p.stderr or "no output")[-500:]}
                f = r.get("full") or {}
                name = job["name"].replace("v7 with", f"{BASE} with") if job.get("kind") == "brake" else job["name"]
                result["tracks"].append({"id": key, "name": name, "error": r.get("error"),
                                         "curve": r.get("curve"), "return": f.get("total_return"),
                                         "worst_dip": f.get("max_drawdown"), "trades": f.get("trades"),
                                         **({"entries": r.get("trades"), "forecasts": r.get("forecasts")}
                                            if key == BASE else {})})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=str))
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Forward-test shadow tracks")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--start", default=START)
    a = ap.parse_args(argv)
    r = run(a.source, a.start)
    for t in r["tracks"]:
        print(t["id"], t.get("return"), t.get("trades"), t.get("error") or "")
    print(r.get("note", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
