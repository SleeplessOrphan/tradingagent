"""Research: replay v9, v10 and v11 from EVERY trading day between 28 Dec 2023 and 29 Jan 2024 (Kirsten, 30 Nov 2026).

research/multi_start.py replays from 5 start dates (2, 4, 9, 17, 24 Jan 2024). Kirsten asked to widen that to 5 days
before the earliest and 5 days after the latest: 28 Dec 2023 to 29 Jan 2024, about 21 trading days. Each replay is
the same keyless child process agent/regimes.py and research/multi_start.py use (saved prices only, no AI).

Starts before 2 Jan 2024 have a few days with no saved real option prices, so their first trades are estimated;
the "real_share" column shows how many trades were real-priced and the >=90% rule is applied per start.

Results: research/results/multi_start_wide.json (every replay) and multi_start_wide.md (plain-English summary),
saved after every replay so a run cut short keeps what it finished.

    python -m research.multi_start_wide --source auto
    python -m research.multi_start_wide --source synthetic --years 0.5 --only v9 --first 2024-01-02 --last 2024-01-04
"""
from __future__ import annotations

import argparse
import json
import pickle
import statistics
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

from agent.config import BACKTEST, ROOT, TRAIN_UNIVERSE, WATCHLIST
from research.multi_start import FIRST_REAL_DAY, START_DATES, _row, promoted_versions

OUT = ROOT / "research" / "results" / "multi_start_wide.json"
VERSIONS = ["v9", "v10", "v11"]
FIRST, LAST = "2023-12-28", "2024-01-29"
MIN_REAL = 0.90


def start_days(prices: dict, first: str, last: str) -> list[tuple[str, int]]:
    """(day, offset) for each trading day in [first, last]; offset = trading days after the first real-price day
    (negative before it), the same meaning as IMPROVE.multi_start_offsets."""
    import pandas as pd

    idx = prices["SPY"].index
    base = int((idx < pd.Timestamp(BACKTEST.real_prices_from)).sum())
    days = [d for d in idx if pd.Timestamp(first) <= d <= pd.Timestamp(last)]
    return [(d.date().isoformat(), int(idx.get_loc(d)) - base) for d in days]


def summarise(results: list[dict]) -> dict:
    out = {}
    spy = {}
    for e in results:
        ok = [r for r in e["starts"] if r["return"] is not None and (r["real_share"] or 0) >= MIN_REAL]
        rets = [r["return"] for r in ok]
        for r in e["starts"]:
            if r["spy_return"] is not None:
                spy[r["planned_start"]] = r["spy_return"]
        out[e["id"]] = {"starts_run": len(e["starts"]), "starts_real": len(ok),
                        "average": statistics.mean(rets) if rets else None,
                        "median": statistics.median(rets) if rets else None,
                        "best": max(rets) if rets else None, "worst": min(rets) if rets else None,
                        "beat_sp": sum(1 for r in ok if r["spy_return"] is not None and r["return"] > r["spy_return"])}
    if spy:
        out["sp500"] = {"average": statistics.mean(spy.values()), "best": max(spy.values()), "worst": min(spy.values())}
    by = {e["id"]: {r["planned_start"]: r for r in e["starts"]} for e in results}
    pairs = {}
    for a, b in (("v10", "v9"), ("v11", "v9"), ("v11", "v10")):
        if a in by and b in by:
            common = [s for s in by[a] if s in by[b] and by[a][s]["return"] is not None and by[b][s]["return"] is not None
                      and (by[a][s]["real_share"] or 0) >= MIN_REAL and (by[b][s]["real_share"] or 0) >= MIN_REAL]
            wins = sum(1 for s in common if by[a][s]["return"] > by[b][s]["return"])
            pairs[f"{a}_vs_{b}"] = {"wins": wins, "of": len(common),
                                    "avg_gap": statistics.mean(by[a][s]["return"] - by[b][s]["return"] for s in common)
                                    if common else None}
    out["head_to_head"] = pairs
    return out


def _pct(x):
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def _plain_summary(ids: list[str], s: dict, n_days: int) -> str:
    """Two plain sentences for a beginner, using only numbers already in the summary."""
    ranked = [v for v in ids if s[v]["average"] is not None]
    if not ranked:
        return (f"None of the {n_days} start days had enough real option prices to count. "
                "Nothing can be said about which version did best.")
    best = max(ranked, key=lambda v: s[v]["average"])
    x = s[best]
    spy = (f"the S&P 500 (buy and hold) averaged {_pct(s['sp500']['average'])}" if "sp500" in s
           else "no S&P 500 figure was saved")
    return (f"{best} did best, with {x['starts_real']} of {x['starts_run']} start days counted and an average "
            f"return of {_pct(x['average'])}. Over the same {n_days} start days, {spy}.")


def write_md(path: Path, data: dict) -> None:
    res, s = data["results"], data["summary"]
    starts = sorted({r["planned_start"] for e in res for r in e["starts"]})
    ids = [e["id"] for e in res]
    by = {e["id"]: {r["planned_start"]: r for r in e["starts"]} for e in res}
    days = data.get("start_days") or [FIRST, LAST]
    lines = [f"# {', '.join(ids)} from every start day, {days[0]} to {days[-1]}", "",
             _plain_summary(ids, s, len(starts)), "",
             f"Generated {data['generated_at']}. Replays end {data.get('end') or 'n/a'}. Saved real option prices only, "
             f"no AI. A start counts only if at least {MIN_REAL:.0%} of its trades used real prices.", "",
             "## Summary", "", "| Version | Starts counted | Average | Median | Worst | Best | Beat S&P |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for v in ids:
        x = s[v]
        lines.append(f"| {v} | {x['starts_real']} of {x['starts_run']} | {_pct(x['average'])} | {_pct(x['median'])} | "
                     f"{_pct(x['worst'])} | {_pct(x['best'])} | {x['beat_sp']} |")
    if "sp500" in s:
        lines.append(f"| S&P 500 (buy and hold) | {len(starts)} | {_pct(s['sp500']['average'])} | | "
                     f"{_pct(s['sp500']['worst'])} | {_pct(s['sp500']['best'])} | |")
    lines += ["", "## Head to head (same start day)", ""]
    for k, x in s["head_to_head"].items():
        a, b = k.split("_vs_")
        lines.append(f"- {a} beat {b} from {x['wins']} of {x['of']} start days (average gap {_pct(x['avg_gap'])}).")
    lines += ["", "## Every start day", "", "| Start | " + " | ".join(ids) + " | S&P |",
              "| --- | " + " | ".join("---" for _ in ids) + " | --- |"]
    for st in starts:
        cells, spy = [], None
        for v in ids:
            r = by[v].get(st)
            if not r or r["return"] is None:
                cells.append("error" if r and r["error"] else "")
                continue
            spy = r["spy_return"] if r["spy_return"] is not None else spy
            share = r["real_share"] or 0
            flag = "" if share >= MIN_REAL else f" (only {share:.0%} real)"
            cells.append(_pct(r["return"]) + flag)
        mark = " (one of the original 5)" if st in START_DATES else ""
        lines.append(f"| {st}{mark} | " + " | ".join(cells) + f" | {_pct(spy)} |")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")


def _save(out: Path, results: list[dict], source: str, years: float, days: list) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    ends = [r["end"] for e in results for r in e["starts"] if r.get("end")]
    data = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": source,
            "years_from_2_jan": years, "first": FIRST, "last": LAST, "end": max(ends) if ends else None,
            "start_days": [d for d, _ in days], "results": results, "summary": summarise(results)}
    out.write_text(json.dumps(data, indent=1, default=str))
    write_md(out, data)


def run(source: str = "auto", years: float | None = None, only: list[str] | None = None, out: Path = OUT,
        first: str = FIRST, last: str = LAST, workers: int = 3) -> dict:
    from agent.data import load_prices
    from agent.improve.loop import _subprocess_env, real_years

    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    rough = years or round((date.today() - FIRST_REAL_DAY).days / 365.25, 4)
    prices = load_prices(universe, years=rough + BACKTEST.warmup_years, source=source)
    years = years or real_years(prices) or rough
    days = start_days(prices, first, last)
    jobs = promoted_versions(only or VERSIONS)
    results = [{"id": vid, "name": job["name"], "starts": []} for vid, job in jobs]
    with tempfile.TemporaryDirectory() as tmp:
        pfile = Path(tmp) / "prices.pkl"
        pfile.write_bytes(pickle.dumps(prices))
        lock = threading.Lock()

        def one(task):
            i, (vid, job), (day, off) = task
            y = round(years - off / 252, 4)
            jf, o = Path(tmp) / f"{vid}_{off}.job.json", Path(tmp) / f"{vid}_{off}.json"
            jf.write_text(json.dumps(job))
            cmd = [sys.executable, "-m", "agent.regimes", "--worker", "--job", str(jf), "--prices", str(pfile),
                   "--out", str(o), "--years", str(y)]
            try:
                p = subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=3 * 3600)
                r = json.loads(o.read_text()) if o.exists() else {"error": (p.stderr or "no output")[-300:]}
            except subprocess.TimeoutExpired:
                r = {"error": "it took too long and was stopped"}
            except Exception as e:  # one broken replay must not stop the study
                r = {"error": f"{type(e).__name__}: {e}"}
            row = {**_row(day, r), "planned_start": day, "offset": off, "years": y}
            with lock:
                results[i]["starts"].append(row)
                results[i]["starts"].sort(key=lambda r: r["planned_start"])
                _save(out, results, source, years, days)
            print(vid, day, "error" if row["error"] else row["return"], row["real_share"], flush=True)

        tasks = [(i, jv, d) for d in days for i, jv in enumerate(jobs)]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(one, tasks))
    _save(out, results, source, years, days)
    return json.loads(out.read_text())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Replay v9-v11 from every trading day 28 Dec 2023 to 29 Jan 2024")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--only", default=None, help="comma-separated ids, e.g. v9,v11")
    ap.add_argument("--first", default=FIRST)
    ap.add_argument("--last", default=LAST)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    res = run(a.source, a.years, a.only.split(",") if a.only else None, a.out, a.first, a.last, a.workers)
    print(json.dumps(res["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
