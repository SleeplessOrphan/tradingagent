"""Research: list the trades that older techniques priced from estimates instead of real option prices (aim A3).

A result only counts as "real" when at least 90% of its trades used real option prices. Before anyone spends
paid-data credit (aim A5) we need to know which option contracts are missing and how many. Each technique is
replayed once from 2 January 2024 (the same keyless child process as research/multi_start.py, with keep_trades on).

    python -m research.missing_prices                       # every technique best_by_type.json labelled estimated
    python -m research.missing_prices --only cut60_skip55,v7
    python -m research.missing_prices --source synthetic --years 0.5 --only v7 --out /tmp/m.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

from agent import regimes
from agent.config import BACKTEST, ROOT, TRAIN_UNIVERSE, WATCHLIST
from agent.version_pack import REAL_SHARE

OUT = ROOT / "research" / "results" / "missing_prices.csv"
BEST = ROOT / "research" / "results" / "best_by_type.json"
FIRST_REAL_DAY = date(2024, 1, 2)
COLUMNS = ["technique", "ticker", "entry_date", "exit_date", "kind", "strike", "expiry", "style"]


def estimated_techniques(path: Path = BEST) -> list[str]:
    """Technique ids with at least one start date labelled estimated (same test as best_by_type.py)."""
    if not path.exists():
        return []
    results = json.loads(path.read_text()).get("results", [])
    return [r["id"] for r in results
            if any(s.get("real_share") is None or s["real_share"] < REAL_SHARE - 1e-9 for s in r.get("starts", []))]


def split_trades(trades: list[dict]) -> tuple[list[dict], list[dict]]:
    """(real-priced, estimated) among trades entered from the first real-price day on."""
    # ISO date strings compare correctly as text.
    kept = [t for t in trades if str(t.get("date") or "")[:10] >= FIRST_REAL_DAY.isoformat()]
    return [t for t in kept if t.get("occ")], [t for t in kept if not t.get("occ")]


def _row(tid: str, t: dict) -> dict:
    return {"technique": tid, "ticker": t.get("symbol"), "entry_date": t.get("date"), "exit_date": t.get("exit_date"),
            "kind": t.get("kind"), "strike": t.get("strike"), "expiry": t.get("expiry"),
            "style": t.get("style") or "unknown"}


def _contract(r: dict) -> tuple:
    return (r["ticker"], r["kind"], r["strike"], r["expiry"])


def _replay(tid: str, job: dict, pfile: Path, years: float, tmp: Path) -> dict:
    jf, o = tmp / f"{tid}.job.json", tmp / f"{tid}.json"
    jf.write_text(json.dumps({**job, "keep_trades": True}))
    cmd = [sys.executable, "-m", "agent.regimes", "--worker", "--job", str(jf), "--prices", str(pfile),
           "--out", str(o), "--years", str(years)]
    try:
        from agent.improve.loop import _subprocess_env
        p = subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=3 * 3600)
        return json.loads(o.read_text()) if o.exists() else {"error": (p.stderr or "no output")[-300:]}
    except subprocess.TimeoutExpired:
        return {"error": "it took too long and was stopped"}
    except Exception as e:  # one broken replay must not stop the study
        return {"error": f"{type(e).__name__}: {e}"}


def _counts(c: Counter) -> str:
    return ", ".join(f"{k} {n}" for k, n in c.most_common()) or "none"


def report(entries: list[dict]) -> str:
    ok = [e for e in entries if not e.get("error")]
    rows = [r for e in ok for r in e["missing"]]
    spreads = sum(r["style"] == "spread" for r in rows)
    contracts = len({(e["id"], *_contract(r)) for e in ok for r in e["missing"]})
    if not rows:
        reason = "none were missing"
    elif spreads * 2 >= len(rows):
        reason = "spreads are always priced from estimates today"
    else:
        reason = "the real price files do not hold those single-option contracts"
    L = ["# Trades priced from estimates", "",
         f"{len(rows)} trades in the real-price period had no real option price ({spreads} of them spreads), "
         f"which would take prices for {contracts} option contracts. "
         f"The main reason: {reason}.", ""]
    for e in entries:
        L.append(f"## {e['id']}")
        if e.get("error"):
            L += ["", f"The replay failed, so there are no numbers for this technique: {e['error']}", ""]
            continue
        m = e["missing"]
        L += ["", f"- Trades in the real-price period: {e['real'] + len(m)}",
              f"- Priced from real option prices: {e['real']}", f"- Priced from estimates: {len(m)}",
              f"- Estimated, by ticker: {_counts(Counter(r['ticker'] for r in m))}",
              f"- Estimated, by style: {_counts(Counter(r['style'] for r in m))}",
              f"- Distinct option contracts that would need prices: {len({_contract(r) for r in m})}", ""]
    return "\n".join(L)


def run(source: str = "auto", years: float | None = None, only: list[str] | None = None, out: Path = OUT) -> list[dict]:
    from agent.data import load_prices
    from agent.improve.loop import real_years

    ids = only or estimated_techniques()
    all_jobs = regimes.jobs()
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    if not years:
        rough = round((date.today() - FIRST_REAL_DAY).days / 365.25, 4)
        prices = load_prices(universe, years=rough + BACKTEST.warmup_years, source=source)
        years = real_years(prices) or rough
    else:
        prices = load_prices(universe, years=years + BACKTEST.warmup_years, source=source)
    entries: list[dict] = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        pfile = tmp / "prices.pkl"
        pfile.write_bytes(pickle.dumps(prices))
        for tid in ids:
            if tid not in all_jobs:
                entries.append({"id": tid, "error": "this technique id is not known"})
                continue
            r = _replay(tid, all_jobs[tid], pfile, years, tmp)
            if r.get("error"):
                text = str(r["error"]).strip()
                entries.append({"id": tid, "error": text.splitlines()[0][:300] if text else "no details"})
                continue
            real, est = split_trades(r.get("trades") or [])
            entries.append({"id": tid, "real": len(real), "missing": [_row(tid, x) for x in est]})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(r for e in entries for r in e.get("missing", []))
    out.with_suffix(".md").write_text(report(entries) + "\n")
    return entries


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="List trades priced from estimates instead of real option prices")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--only", default=None, help="comma-separated technique ids, e.g. v7,cut60_skip55")
    ap.add_argument("--out", type=Path, default=OUT, help="CSV path; the report is the same name ending .md")
    a = ap.parse_args(argv)
    for e in run(a.source, a.years, [x for x in a.only.split(",") if x] if a.only else None, a.out):
        print(e["id"], "error" if e.get("error") else f"{len(e['missing'])} estimated, {e['real']} real")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
