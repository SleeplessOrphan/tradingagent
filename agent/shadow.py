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
import csv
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
TRACKS = ["v8", "index_qqq_70", "fix_streak_qqq70", "earn_075", "risk3", "risk5", "trend_cut60", "v7", "v7_risk5"]  # ids from agent/regimes.py, built on BASE
def _live_version(default: str = "v8") -> str:
    """The current champion (what account 1 trades), so the add-ons are always built on it."""
    try:
        return json.loads((SCORE_DIR / "champion.json").read_text()).get("champion") or default
    except (OSError, ValueError):
        return default


BASE = _live_version()        # the version the add-ons are built on (the current champion)
if BASE not in TRACKS:        # a newer champion: its own line first; the older versions stay for comparison
    TRACKS = [BASE] + TRACKS
# Kirsten (30 Nov): practice-trade v9, v10 and every later version that is no longer live, every day (log only),
# so older champions keep a live record next to the one trading now. With v12 live that is v9, v10 and v11.
FIRST_PRACTICE = 9


def practice_versions(base: str = BASE) -> list[str]:
    """v9 up to the version before the champion (or v9 and v10 if the champion is not a plain vN)."""
    from . import regimes
    top = int(base[1:]) - 1 if base[:1] == "v" and base[1:].isdigit() else 10
    return [f"v{n}" for n in range(FIRST_PRACTICE, top + 1) if f"v{n}" in regimes.VERSIONS]


PRACTICE = practice_versions()
TRACKS = TRACKS + [v for v in PRACTICE if v not in TRACKS]
# "risk5" is the champion at 5% per trade with no brakes (built on BASE below), shadowed every day too.
OUT = SCORE_DIR / "shadow.json"
# Kirsten (30 Nov): on days the champion stands aside (logs/stand_aside.csv), practice-trade this version instead
# and note whether it would have made money. Simulated fills only: it never touches a paper account.
SITOUT_TRACK = "v10_risk5"
if SITOUT_TRACK not in TRACKS:
    TRACKS = TRACKS + [SITOUT_TRACK]


def sitout_days(log_file: Path | None = None) -> list[str]:
    """Trading days on which account 1's champion stood aside on purpose (from its run log)."""
    import csv
    from .config import LOG_DIR
    f = log_file or (LOG_DIR / "stand_aside.csv")
    try:
        with f.open() as fh:
            return sorted({r["run_at"][:10] for r in csv.DictReader(fh) if r.get("run_at")})
    except OSError:
        return []


def sitout_report(entries: list | None, days: list[str]) -> dict:
    """The practice track's trades opened on stand-aside days, and whether they made money (simulated prices;
    a trade still open is valued at the last close)."""
    rows = [t for t in (entries or []) if t.get("date") in set(days)]
    done = [t for t in rows if t.get("pnl") is not None]
    total = round(sum(t["pnl"] for t in done), 2) if done else 0.0
    return {"track": SITOUT_TRACK, "days": days, "trades": rows, "total_pnl": total,
            "verdict": ("no stand-aside days yet" if not days else "no practice trades on those days" if not rows
                        else ("would have made a profit" if total > 0 else "would have lost money" if total < 0
                              else "would have broken even")),
            "note": "simulated option prices and fills; trades still open are valued at the last close"}


def track_name(key: str, job: dict) -> str:
    """Every track names its version, e.g. "v8 at 5% per trade, no brakes", "v8 + a QQQ call ..."."""
    name = job["name"]
    if job.get("kind") == "brake":
        name = name.replace("v7 with", f"{BASE} at", 1)
    name = name.replace("Current version", BASE)
    if name.startswith("Plus "):
        name = name[5:]
    if not name[:1] == "v" or not name[1:2].isdigit():
        name = f"{BASE} + {name[:1].lower()}{name[1:]}"
    return name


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
    result = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "start": start, "base": BASE,
              "days": len(days), "tracks": [], "practice": [v for v in PRACTICE if v in tracks] +
              (["risk5"] if "risk5" in tracks else [])}
    if len(days) < 2:
        result["note"] = f"starts on {start}; nothing to show until two trading days have passed"
        if len(days) == 1 and SITOUT_TRACK in tracks:   # the sit-out practice track can already score day one
            tracks = [SITOUT_TRACK]
        else:
            tracks = []
    if tracks:
        years = len(days) / 252.0
        regimes.BASE = BASE
        all_jobs = regimes.jobs()
        if "v10" in regimes.VERSIONS:
            all_jobs[SITOUT_TRACK] = {"kind": "version", "name": "v10 at 5% per trade, no brakes (practice on v11's sit-out days)",
                                      "file": regimes.VERSIONS["v10"][1], "strategy": {"risk_per_trade_pct": 0.05}}
        all_jobs["v7_risk5"] = {"kind": "version", "name": "v7 at 5% per trade, no brakes", "file": regimes.VERSIONS["v7"][1],
                                "strategy": {"risk_per_trade_pct": 0.05}}
        with tempfile.TemporaryDirectory() as tmp:
            pfile = Path(tmp) / "prices.pkl"
            pfile.write_bytes(pickle.dumps(prices))
            for key in tracks:
                if key not in all_jobs:
                    result["tracks"].append({"id": key, "name": key, "error": "unknown version"})
                    continue
                job = {**all_jobs[key], "keep_trades": key in (BASE, SITOUT_TRACK)}
                jf, o = Path(tmp) / f"{key}.job.json", Path(tmp) / f"{key}.json"
                jf.write_text(json.dumps(job))
                p = subprocess.run([sys.executable, "-m", "agent.regimes", "--worker", "--job", str(jf),
                                    "--prices", str(pfile), "--out", str(o), "--years", str(years + (1 / 252 if key == SITOUT_TRACK else 0)), "--windows", "1"],
                                   cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=3600)
                r = json.loads(o.read_text()) if o.exists() else {"error": (p.stderr or "no output")[-500:]}
                f = r.get("full") or {}
                name = track_name(key, job)
                result["tracks"].append({"id": key, "name": name, "error": r.get("error"),
                                         "curve": r.get("curve"), "return": f.get("total_return"),
                                         "worst_dip": f.get("max_drawdown"), "trades": f.get("trades"),
                                         **({"entries": r.get("trades"), "forecasts": r.get("forecasts")}
                                            if key in (BASE, SITOUT_TRACK) else {})})
                if key == SITOUT_TRACK:   # starts a day early: the first simulated day has no forecasts to trade yet
                    result["sitout"] = sitout_report(r.get("trades"), sitout_days())
    # Kirsten (30 Nov): practice-trade the Magic 8 Ball ideas #45, #54 and #62 every day, logged only
    # (agent/shadow_crazy.py, simulated fills, never sent to a broker)
    try:
        from . import shadow_crazy
        result["crazy"] = shadow_crazy.run(prices, start)
        champ = next((t for t in result["tracks"] if t.get("id") == BASE and not t.get("error")), {})
        shadow_crazy.add_races(result["crazy"], champ.get("curve") or [], BASE)   # Kirsten (30 Nov): 10-day races
        # Kirsten (1 Dec): the Switcher's same-day gap rule as a practice book (look-back uses the champion's replay)
        history = []
        try:
            with (SCORE_DIR / "champion_backtest" / "equity.csv").open() as fh:
                history = [[r[0][:10], float(r[1])] for r in list(csv.reader(fh))[1:] if len(r) > 1 and r[1]]
        except (OSError, ValueError):
            pass
        shadow_crazy.add_gap_switch(result["crazy"], prices, start, champ.get("curve") or [], history, BASE)
        # Kirsten (1 Dec): tech ideas #178 and #187 on the cybersecurity names (agent/shadow_tech.py), log only
        try:
            from . import shadow_tech
            cyber = load_prices(shadow_tech.CYBER, years=1.0, source=source, use_cache=False)
            result["crazy"]["ideas"] += shadow_tech.run(cyber, start)
        except Exception as exc:
            result["crazy"]["ideas"].append({"id": "cyber178", "name": "#178 and #187 tech books", "error": repr(exc)})
    except Exception as exc:   # a practice book must never stop the nightly run
        result["crazy"] = {"error": repr(exc)}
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
    if r.get("sitout"):
        so = r["sitout"]
        print(f"v11 sit-out days {so['days']}: {SITOUT_TRACK} {so['verdict']} ({so['total_pnl']:+.0f} dollars)")
    for t in (r.get("crazy") or {}).get("ideas", []):
        print(t["name"], t.get("return"), t.get("trades"), t.get("error") or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
