"""Research: replay every promoted version from the 5 start dates (aim A3: one start date proves nothing).

For each promoted version (v5, v6, ... the `version` jobs of agent.regimes) the backtest is run from 2, 4, 9, 17 and
24 January 2024 (IMPROVE.multi_start_offsets trading days after the first real-price day). Each run is the same keyless
child process agent/regimes.py uses. Results go to research/results/multi_start.json, saved after every version so a
run cut short by the workflow time limit keeps what it finished.

    python -m research.multi_start --source auto
    python -m research.multi_start --source synthetic --years 0.5 --only v8,v9
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import subprocess
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

from agent import regimes
from agent.config import BACKTEST, IMPROVE, ROOT, TRAIN_UNIVERSE, WATCHLIST
from agent.version_pack import real_share

OUT = ROOT / "research" / "results" / "multi_start.json"
FIRST_REAL_DAY = date(2024, 1, 2)
# The five start dates the offsets above land on (kept as a list so the file says them out loud).
START_DATES = ["2024-01-02", "2024-01-04", "2024-01-09", "2024-01-17", "2024-01-24"]


def promoted_versions(only: list[str] | None = None) -> list[tuple[str, dict]]:
    """The promoted versions (v<number>), not forecaster experiments like v8_mlp or brakes."""
    out = [(k, j) for k, j in regimes.jobs().items() if j["kind"] == "version" and re.fullmatch(r"v\d+", k)]
    out.sort(key=lambda kj: int(kj[0][1:]))
    return [(k, j) for k, j in out if not only or k in only]


def _row(start: str, r: dict) -> dict:
    row = {"start": start, "planned_start": start, "end": None, "return": None, "spy_return": None, "worst_dip": None, "trades": None,
           "real_share": None, "error": None}
    if r.get("error"):
        # Short and free of Python tracebacks: this is read by a beginner.
        text = str(r["error"]).strip()
        msg = text.splitlines()[0][:300] if text else "no details"
        row["error"] = f"The replay from {start} failed: {msg}"
        return row
    f = r.get("full") or {}
    period = r.get("period") or [None, None]
    share = real_share(r)
    # Report the day the replay really began, so a drifting window shows up instead of hiding behind the label.
    row.update({"start": period[0] or start, "end": period[1], "return": f.get("total_return"), "spy_return": r.get("spy_return"),
                "worst_dip": f.get("max_drawdown"), "trades": f.get("trades"),
                "real_share": None if share is None else round(share, 4)})
    return row


def _write(out: Path, results: list[dict], source: str, years: float) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "source": source, "years": years, "start_dates": START_DATES, "results": results},
                              indent=1, default=str))


def run(source: str = "auto", years: float | None = None, only: list[str] | None = None, out: Path = OUT,
        keep_existing: bool = False) -> dict:
    from agent.data import load_prices
    from agent.improve.loop import _subprocess_env

    from agent.improve.loop import real_years

    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    if not years:
        # Count trading days from the first real-price day (as the improve loop does) so the window starts on 2 Jan.
        rough = round((date.today() - FIRST_REAL_DAY).days / 365.25, 4)
        prices = load_prices(universe, years=rough + BACKTEST.warmup_years, source=source)
        years = real_years(prices) or rough
    else:
        prices = load_prices(universe, years=years + BACKTEST.warmup_years, source=source)
    results: list[dict] = []
    if keep_existing and out.exists():
        # Old rows stay on disk the whole time; a row for a version replayed again is replaced, not duplicated.
        try:
            redo = {k for k, _ in promoted_versions(only)}
            results = [r for r in json.loads(out.read_text()).get("results", []) if r.get("id") not in redo]
        except (ValueError, OSError):
            results = []
    _write(out, results, source, years)
    with tempfile.TemporaryDirectory() as tmp:
        pfile = Path(tmp) / "prices.pkl"
        pfile.write_bytes(pickle.dumps(prices))
        for vid, job in promoted_versions(only):
            rows = []
            for start, off in zip(START_DATES, IMPROVE.multi_start_offsets):
                y = round(years - off / 252, 4)
                jf, o = Path(tmp) / f"{vid}_{off}.job.json", Path(tmp) / f"{vid}_{off}.json"
                jf.write_text(json.dumps(job))
                cmd = [sys.executable, "-m", "agent.regimes", "--worker", "--job", str(jf), "--prices", str(pfile),
                       "--out", str(o), "--years", str(y)]
                try:
                    p = subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True,
                                       timeout=3 * 3600)
                    r = json.loads(o.read_text()) if o.exists() else {"error": (p.stderr or "no output")[-300:]}
                except subprocess.TimeoutExpired:
                    r = {"error": "it took too long and was stopped"}
                except Exception as e:  # one broken replay must not stop the study
                    r = {"error": f"{type(e).__name__}: {e}"}
                rows.append(_row(start, r))
            results.append({"id": vid, "name": job["name"], "starts": rows})
            _write(out, results, source, years)
    return json.loads(out.read_text())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Replay every promoted version from 5 start dates")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--only", default=None, help="comma-separated ids, e.g. v8,v9")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    res = run(a.source, a.years, a.only.split(",") if a.only else None, a.out)
    for e in res["results"]:
        print(e["id"], [r["return"] if not r["error"] else "error" for r in e["starts"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
