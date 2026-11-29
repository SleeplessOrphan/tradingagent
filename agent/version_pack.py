"""The version pack: every promoted version is measured the same way (Kirsten, 2026-11-29).

After each promotion the Improve workflow calls `python -m agent.version_pack queue`. For the current champion
it starts the "Versions, brakes and switching" workflow once per history length that has no results yet:

    regimes --base vN --only <PACK> --tag packvN_3y | packvN_5y | packvN_12y

Each run writes scores/regimes_packvN_<h>.json (numbers + gate verdict against vN) and versions_packvN_<h>.json
(the chart lines). The dashboard reads them for the 5% line, the add-on lines and the "version pack" table.
A request is not repeated for 8 hours (scores/pack_queue.json), so back-to-back Improve runs start it once.

    python -m agent.version_pack status          # what is done / missing for the champion
    python -m agent.version_pack queue           # start the missing runs (needs GH_TOKEN, in GitHub Actions)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import SCORE_DIR

# The lines every version gets, built on that version (ids from agent/regimes.py). Add a new add-on here and
# every later version is measured with it too.
PACK = {
    "risk5": "at 5% per trade, no brakes",
    "risk3": "at 3% per trade, no brakes",
    "earn_075": "+ earnings lottery tickets (0.75% each)",
    "index_qqq_70": "+ QQQ call in very broad, calm rallies",
    "fix_streak_qqq70": "+ QQQ call + 5-day pause after 2 stops",
    "trend_cut60": "+ breadth 60% rule (short holds in broad rallies)",
}
# history length -> (years, extra regimes options). 12 years needs the free long price history.
HORIZONS = {
    "3y": ("", ""),
    "5y": ("5", ""),
    "12y": ("12", "--windows 24 --warmup 4 --source yfinance"),
}
# the numbers the pack reports for every line (keys of a regimes result row)
NUMBERS = ["return", "worst_dip", "sharpe", "calmar", "profit_factor", "recovery_days", "quiet_return"]
QUEUE = SCORE_DIR / "pack_queue.json"
RETRY = timedelta(hours=8)


def champion(score_dir: Path = SCORE_DIR) -> str | None:
    try:
        return json.loads((score_dir / "champion.json").read_text()).get("champion")
    except (OSError, ValueError):
        return None


def tag(version: str, horizon: str) -> str:
    return f"pack{version}_{horizon}"


def line_name(version: str, key: str) -> str:
    return version if key == version else f"{version} {PACK.get(key, key)}"


def missing(version: str, score_dir: Path = SCORE_DIR) -> list[str]:
    """History lengths with no pack results (or results lacking a pack line) for this version."""
    out = []
    for h in HORIZONS:
        try:
            ids = {r.get("id") for r in json.loads((score_dir / f"regimes_{tag(version, h)}.json").read_text())["results"]}
        except (OSError, ValueError, KeyError):
            ids = set()
        if not {version, *PACK} <= ids:
            out.append(h)
    return out


def _dispatch(version: str, horizon: str) -> bool:
    years, extra = HORIZONS[horizon]
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not repo:
        print("GITHUB_REPOSITORY not set: not starting", tag(version, horizon))
        return False
    cmd = ["gh", "api", "-X", "POST", f"repos/{repo}/actions/workflows/regimes.yml/dispatches", "-f", "ref=main",
           "-f", f"inputs[only]={','.join([version, *PACK])}", "-f", f"inputs[base]={version}",
           "-f", f"inputs[tag]={tag(version, horizon)}", "-f", f"inputs[years]={years}", "-f", f"inputs[extra]={extra}"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print("started" if p.returncode == 0 else f"could not start ({p.stderr.strip()[:200]})", tag(version, horizon))
    return p.returncode == 0


def queue(score_dir: Path = SCORE_DIR, now: datetime | None = None, dispatch=_dispatch) -> list[str]:
    """Start the missing pack runs for the current champion (at most once per 8 hours each)."""
    v = champion(score_dir)
    if not v:
        return []
    now = now or datetime.now(timezone.utc)
    qf = score_dir / QUEUE.name
    try:
        asked = json.loads(qf.read_text())
    except (OSError, ValueError):
        asked = {}
    started = []
    for h in missing(v, score_dir):
        t = tag(v, h)
        when = asked.get(t)
        if when and now - datetime.fromisoformat(when) < RETRY:
            continue
        if dispatch(v, h):
            asked[t] = now.isoformat(timespec="seconds")
            started.append(t)
    if started:
        qf.write_text(json.dumps(asked, indent=1))
    return started


def summary(version: str, score_dir: Path = SCORE_DIR) -> dict:
    """The pack for one version: per history length, each line's numbers and its gate verdict against the version."""
    out = {"version": version, "lines": [line_name(version, k) for k in [version, *PACK]], "horizons": {}}
    for h in HORIZONS:
        try:
            d = json.loads((score_dir / f"regimes_{tag(version, h)}.json").read_text())
        except (OSError, ValueError):
            continue
        rows = {r.get("id"): r for r in d.get("results", [])}
        lines = []
        for k in [version, *PACK]:
            r = rows.get(k)
            if not r:
                continue
            g = r.get("gate_vs_v7") or {}
            lines.append({"id": k, "name": line_name(version, k), "error": r.get("error"),
                          **{n: r.get(n) for n in NUMBERS},
                          "real_prices": is_real(r),
                          "gate": None if k == version or not g else ("passes" if g.get("passed") else "fails: " + ", ".join(g.get("failed") or []))})
        out["horizons"][h] = {"generated_at": d.get("generated_at"), "spy_quiet_return": d.get("spy_quiet_return"),
                              "spy_return": _spy_return(d.get("spy")), "lines": lines}
    return out


REAL_SHARE = 0.9   # same bar as the gate (IMPROVE.min_real_share)


def real_share(row: dict | None) -> float | None:
    """Share of the trades entered since real prices begin (Jan 2024) that were priced from real option bars;
    None when the run used estimates only. Older results without the count fall back to all trades."""
    p = (row or {}).get("pricing") or {}
    if p.get("option_prices") != "real":
        return None
    n = p.get("trades_in_real_period", p.get("trades")) or 0
    return min((p.get("trades_real_priced") or 0) / n, 1.0) if n else None


def is_real(row: dict | None) -> bool:
    """True only when the result's trades since Jan 2024 really used real option prices: at least 90% of them, and
    90% of the add-on's own trades too (an add-on whose own trades fell back to estimates is not "real")."""
    s = real_share(row)
    if s is None or s < REAL_SHARE - 1e-9:
        return False
    p = (row or {}).get("pricing") or {}
    n_extra = p.get("extra_trades_in_real_period") or 0
    return not n_extra or (p.get("extra_trades_real_priced") or 0) / n_extra >= REAL_SHARE - 1e-9


def _spy_return(spy) -> float | None:
    return round(spy[-1][1] / spy[0][1] - 1, 4) if spy and len(spy) > 1 and spy[0][1] else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure every version the same way")
    ap.add_argument("action", choices=["status", "queue"])
    a = ap.parse_args(argv)
    v = champion()
    if a.action == "queue":
        print("started:", queue() or "nothing new")
    else:
        print(v, "missing:", missing(v) if v else "no champion")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
