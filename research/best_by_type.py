"""Research: replay the best techniques for each kind of quarter from the 5 start dates (aims A4 and A3).

research/market_types.py says which techniques did best in smooth, flat and jumpy quarters, but from one start date
only. This study picks the top techniques per kind (never the champion, none twice), replays each plus the champion
from the 5 start dates of research/multi_start.py, and counts on how many start dates each beat the champion.
Nothing here changes live trading. Results are saved after every technique so a cut-short run keeps what it did.

    python -m research.best_by_type --source auto
    python -m research.best_by_type --source synthetic --years 0.5 --top 1
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

from agent import regimes
from agent.config import BACKTEST, IMPROVE, ROOT, TRAIN_UNIVERSE, WATCHLIST
from agent.version_pack import REAL_SHARE
from research.multi_start import FIRST_REAL_DAY, START_DATES, _row

MARKET_TYPES = ROOT / "research" / "results" / "market_types.json"
OUT = ROOT / "research" / "results" / "best_by_type.json"
KINDS = ("smooth", "flat", "jumpy")


def _champion(tables: dict) -> tuple[str, str]:
    """The line market_types.py labels as the version trading now; scores/champion.json if no table has it."""
    for rows in tables.values():
        for e in rows:
            if "trading now" in e.get("name", ""):
                return e["id"], e["name"]
    try:
        cid = json.loads((ROOT / "scores" / "champion.json").read_text()).get("champion") or ""
    except (OSError, ValueError):
        cid = ""
    return cid, f"{cid}: the version trading now"


def pick(types: dict, top: int = 2) -> tuple[tuple[str, str], list[dict]]:
    """(champion id and name, picked techniques). A technique picked for two kinds appears once."""
    tables = types.get("tables") or {}
    champ_id, champ_name = _champion(tables)
    jobs = regimes.jobs()
    picked: dict[str, dict] = {}
    for kind in KINDS:
        rows = [e for e in tables.get(kind, []) if not e.get("spy") and e["id"] not in (champ_id, "spy") and e["id"] in jobs]
        rows.sort(key=lambda e: e.get("change") or 0, reverse=True)
        for e in rows[:top]:
            p = picked.setdefault(e["id"], {"id": e["id"], "name": e["name"], "picked_for": [], "why": []})
            p["picked_for"].append(kind)
            p["why"].append(f"{kind}: gained ${e.get('change') or 0:,.0f} over {e.get('quarters_played', '?')} quarter(s)")
    return (champ_id, champ_name), list(picked.values())


def _write(out: Path, results: list[dict], source: str, years: float) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": source,
                               "years": years, "start_dates": START_DATES, "results": results}, indent=1, default=str))


def _replay(job: dict, prices_file: Path, years: float, tmp: Path, tag: str) -> list[dict]:
    from agent.improve.loop import _subprocess_env

    rows = []
    for start, off in zip(START_DATES, IMPROVE.multi_start_offsets):
        y = round(years - off / 252, 4)
        jf, o = tmp / f"{tag}_{off}.job.json", tmp / f"{tag}_{off}.json"
        jf.write_text(json.dumps(job))
        cmd = [sys.executable, "-m", "agent.regimes", "--worker", "--job", str(jf), "--prices", str(prices_file),
               "--out", str(o), "--years", str(y)]
        try:
            p = subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=3 * 3600)
            r = json.loads(o.read_text()) if o.exists() else {"error": (p.stderr or "no output")[-300:]}
        except subprocess.TimeoutExpired:
            r = {"error": "it took too long and was stopped"}
        except Exception as e:  # one broken replay must not stop the study
            r = {"error": f"{type(e).__name__}: {e}"}
        rows.append(_row(start, r))
    return rows


def _beats(rows: list[dict], champ_rows: list[dict]) -> int:
    return sum(1 for r, c in zip(rows, champ_rows)
               if r.get("return") is not None and c.get("return") is not None and r["return"] > c["return"])


def run(source: str = "auto", years: float | None = None, top: int = 2, out: Path = OUT) -> dict:
    from agent.data import load_prices
    from agent.improve.loop import real_years

    types = json.loads(Path(MARKET_TYPES).read_text()) if Path(MARKET_TYPES).exists() else {}
    (champ_id, champ_name), picked = pick(types, top)
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    if not years:
        rough = round((date.today() - FIRST_REAL_DAY).days / 365.25, 4)
        prices = load_prices(universe, years=rough + BACKTEST.warmup_years, source=source)
        years = real_years(prices) or rough
    else:
        prices = load_prices(universe, years=years + BACKTEST.warmup_years, source=source)
    jobs = regimes.jobs()
    results: list[dict] = []
    _write(out, results, source, years)
    if not champ_id or champ_id not in jobs:
        return _finish(out, source, years, types)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        pfile = tmp / "prices.pkl"
        pfile.write_bytes(pickle.dumps(prices))
        champ_rows = _replay(jobs[champ_id], pfile, years, tmp, champ_id)
        results.append({"id": champ_id, "name": champ_name, "is_champion": True, "picked_for": [], "beat_champion": None,
                        "starts": champ_rows})
        _write(out, results, source, years)
        for p in picked:
            rows = _replay(jobs[p["id"]], pfile, years, tmp, p["id"])
            results.append({**p, "is_champion": False, "beat_champion": _beats(rows, champ_rows), "starts": rows})
            _write(out, results, source, years)
    return _finish(out, source, years, types)


def _finish(out: Path, source: str, years: float, types: dict) -> dict:
    data = json.loads(out.read_text())
    out.with_suffix(".md").write_text(report(data))
    return data


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def _cells(r: dict) -> list[str]:
    if r.get("error"):
        return [r["start"], r["error"], "", "", ""]
    share = r.get("real_share")
    label = "estimated" if share is None or share < REAL_SHARE - 1e-9 else f"{share * 100:.0f}% real"
    if share is not None and label == "estimated":
        label = f"estimated ({share * 100:.0f}% real)"
    return [r["start"], _pct(r.get("return")), _pct(r.get("spy_return")), _pct(r.get("worst_dip")), label]


def report(data: dict) -> str:
    res = data.get("results", [])
    techs = [e for e in res if not e.get("is_champion")]
    champ = next((e for e in res if e.get("is_champion")), None)
    L = ["# Best technique for each kind of market, replayed from 5 start dates", "",
         "Older techniques looked better than the version trading now in some kinds of quarter, but that came from one "
         "start date. This page replays them from five start dates to see whether the result holds or was luck.", ""]
    if not techs:
        L += ["No technique was picked, because the market types file had no usable lines.", ""]
    for e in techs + ([champ] if champ else []):
        if e.get("is_champion"):
            L += [f"## {e['name']} (the version trading now)", "", "This is the one every technique is compared with.", ""]
        else:
            L += [f"## {e['name']}", "", f"Picked for: {', '.join(e['picked_for'])} quarters ({'; '.join(e.get('why', []))}).",
                  "", f"It beat the version trading now on {e['beat_champion']} of 5 start dates.", ""]
        L += ["| Start date | Return | S&P 500 | Worst dip | Priced from |", "| --- | --- | --- | --- | --- |"]
        L += ["| " + " | ".join(_cells(r)) + " |" for r in e["starts"]]
        L += [""]
    L += ["A start date is labelled estimated when fewer than 90% of its trades were priced from real option prices.", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Replay the best techniques per kind of quarter from 5 start dates")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    res = run(a.source, a.years, a.top, a.out)
    for e in res["results"]:
        print(e["id"], [r["return"] if not r["error"] else "error" for r in e["starts"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
