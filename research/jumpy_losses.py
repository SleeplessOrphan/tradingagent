"""Research: where does the champion win and lose in jumpy markets? (aim A4)

Pausing every new trade while a jumpy warning is on cost the champion a lot, so some of those trades must make
money. This study replays the champion from the 5 start dates (no new backtest code: agent.regimes.run_one in the
same keyless child process multi_start uses), tags every closed trade, and tabulates trades, share that made money
and total profit or loss by quarter label, by each warning on versus off, and (while a warning is on) by call or
put and by ticker. Research only; live trading is not changed.

    python -m research.jumpy_losses --source synthetic --years 1
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from agent import quarter_blocks as qb
from agent.config import BACKTEST, IMPROVE, ROOT, TRAIN_UNIVERSE, WATCHLIST
from research import jumpy_warning, signal_test
from research.multi_start import FIRST_REAL_DAY, START_DATES

OUT_MD = ROOT / "research" / "results" / "jumpy_losses.md"
OUT_JSON = ROOT / "research" / "results" / "jumpy_losses.json"
MIN_TRADES = 10
TOO_FEW = "too few trades to trust"
LABEL_NAMES = ("smooth", "flat", "jumpy")


def tag_trades(trades: list[dict], spy: pd.Series) -> list[dict]:
    """Add the quarter label and the three warnings (as of the last S&P close BEFORE the entry day) to each trade."""
    if not trades:
        return []
    spy = spy.astype(float).sort_index()
    flags = jumpy_warning.warning_flags(spy)
    kinds: dict = {}
    out = []
    for t in trades:
        day = pd.Timestamp(t["date"])
        # strictly before the entry day: the trade opens in the morning, before that day's close exists
        prior = flags[flags.index < day]
        on = prior.iloc[-1] if len(prior) else None
        q = day.to_period("Q")
        if q not in kinds:
            try:
                kinds[q] = qb.kind(spy, q)["kind"]
            except (IndexError, ValueError):   # no closes in that quarter
                kinds[q] = "unknown"
        out.append({**t, "label": kinds[q],
                    **{w: bool(on is not None and on[w]) for w in jumpy_warning.WARNINGS}})
    return out


def _group(per_start: list[list[dict]], keep) -> dict:
    n = [0] * len(per_start)
    wins = [0] * len(per_start)
    pnl = [0.0] * len(per_start)
    for i, rows in enumerate(per_start):
        for t in rows:
            if t.get("pnl") is None or not keep(t):
                continue
            n[i] += 1
            wins[i] += t["pnl"] > 0
            pnl[i] += t["pnl"]
    k = len(per_start) or 1
    total = sum(n)
    return {"trades": total / k, "win_share": sum(wins) / total if total else None, "pnl": sum(pnl) / k,
            "per_start_trades": n}


def _any_on(t: dict) -> bool:
    return any(t.get(w) for w in jumpy_warning.WARNINGS)


def build(per_start: list[list[dict]], out_md=None, out_json=None, errors: list | None = None,
          real_shares: list | None = None) -> dict:
    """per_start: one list of tagged trades per start date that worked. errors: one message per start date that
    failed (those are NOT averaged in). Writes the .md and .json and returns the result."""
    out_md, out_json = out_md or OUT_MD, out_json or OUT_JSON   # looked up now so they can be redirected
    per_start = [[t for t in rows if t.get("pnl") is not None] for rows in per_start]   # closed trades only
    everything = [t for rows in per_start for t in rows]
    res = {
        "start_dates": START_DATES[:len(per_start)],
        "errors": list(errors or []),
        "real_shares": list(real_shares or []),
        "labels": {k: _group(per_start, lambda t, k=k: t.get("label") == k) for k in LABEL_NAMES},
        "warnings": {w: {"on": _group(per_start, lambda t, w=w: bool(t.get(w))),
                         "off": _group(per_start, lambda t, w=w: not t.get(w))} for w in jumpy_warning.WARNINGS},
        "warning_on": {
            "kind": {k: _group(per_start, lambda t, k=k: _any_on(t) and t.get("kind") == k) for k in ("call", "put")},
            "ticker": {s: _group(per_start, lambda t, s=s: _any_on(t) and t.get("symbol") == s)
                       for s in sorted({t["symbol"] for t in everything if _any_on(t)})}},
    }
    res["summary"] = _summary(res)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=1))
    Path(out_md).write_text(_report(res))
    return res


def _candidates(res: dict):
    for k, g in res["labels"].items():
        yield f"{k} quarters", g
    for k, g in res["warning_on"]["kind"].items():
        yield f"{k}s opened while a warning was on", g
    for s, g in res["warning_on"]["ticker"].items():
        yield f"{s} trades opened while a warning was on", g


def _summary(res: dict) -> str:
    if not any(g["trades"] for _, g in _candidates(res)):
        return ("There were no closed trades to look at, so no group can be named as the biggest loser. "
                "Run the study again with more history.")
    groups = [(n, g) for n, g in _candidates(res) if g["trades"] and g["pnl"] < 0]
    if not groups:
        return ("No group of trades lost money overall in this replay. "
                "So there is no clear losing group for a switch to target yet.")
    trusted = [x for x in groups if x[1]["trades"] >= MIN_TRADES] or groups   # a tiny group is not a finding
    name, g = min(trusted, key=lambda x: x[1]["pnl"])
    return (f"The biggest losing group was {name}: about {g['trades']:.0f} trades per start date, "
            f"{_pct(g['win_share'])} of them made money, and they lost {abs(g['pnl']):,.0f} dollars on average. "
            "A smarter switch could pause only that group instead of stopping every new trade.")


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _rows(groups: dict, title: str) -> list[str]:
    out = [f"| {title} | Number of trades | Share that made money | Total profit or loss | Note |", "|" + " --- |" * 5]
    for name, g in groups.items():
        note = TOO_FEW if g["trades"] < MIN_TRADES else ""
        out.append(f"| {name} | {g['trades']:.1f} | {_pct(g['win_share'])} | {g['pnl']:+,.0f} | {note} |")
    return out + [""]


def _report(res: dict) -> str:
    out = ["# Where the champion wins and loses in jumpy markets", "", res["summary"], ""]
    if res.get("errors"):
        out += [f"**Warning: {len(res['errors'])} start date replay(s) failed and are not in these numbers.**", ""]
        out += [f"- {e}" for e in res["errors"]] + [""]
    rs = res.get("real_shares") or []
    if rs:
        ok = all(x is not None and x >= 0.9 for x in rs)
        out += ["Share of trades priced from real option prices, per start date: " + ", ".join(_pct(x) for x in rs)
                + (". This counts as real (at least 90%)." if ok else ". This does NOT count as real (needs at least 90%)."), ""]
    out += ["Numbers are averaged over the start dates (trades per start date are in the JSON file). Profit or loss "
           "is in dollars on the paper account. \"Warning on\" means at least one of the three warnings was on at "
           "the last S&P close before the trade opened. Groups with fewer than "
           f"{MIN_TRADES} trades are marked \"{TOO_FEW}\".", "", "## By quarter type", ""]
    out += _rows(res["labels"], "Quarter")
    for w in jumpy_warning.WARNINGS:
        out += [f"## Warning: {jumpy_warning.LABELS[w]}", ""]
        out += _rows({"on": res["warnings"][w]["on"], "off": res["warnings"][w]["off"]}, "Warning")
    out += ["## While a warning is on: calls versus puts", ""] + _rows(res["warning_on"]["kind"], "Type")
    out += ["## While a warning is on: by stock", ""] + _rows(res["warning_on"]["ticker"], "Stock")
    return "\n".join(out) + "\n"


def _replay(prices: dict, job: dict, years: float) -> list[dict]:
    """The champion from each start date in a keyless child process; returns per start date the raw trades, the
    real-price share and an error message (None when it worked)."""
    from agent.version_pack import real_share
    from agent.improve.loop import _subprocess_env

    runs: list = []
    with tempfile.TemporaryDirectory() as tmp:
        pfile = Path(tmp) / "prices.pkl"
        pfile.write_bytes(pickle.dumps(prices))
        for off in IMPROVE.multi_start_offsets:
            y = round(years - off / 252, 4)
            jf, o = Path(tmp) / f"{off}.job.json", Path(tmp) / f"{off}.json"
            jf.write_text(json.dumps(job))
            cmd = [sys.executable, "-m", "agent.regimes", "--worker", "--job", str(jf), "--prices", str(pfile),
                   "--out", str(o), "--years", str(y)]
            start = START_DATES[len(runs)] if len(runs) < len(START_DATES) else f"offset {off}"
            try:
                subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=3 * 3600)
                r = json.loads(o.read_text()) if o.exists() else {}
                err = None if "trades" in r and not r.get("error") else (
                    (str(r.get("error") or "the child process wrote no result").strip().splitlines() or ["no details"])[0][:300])
            except Exception as e:   # one broken replay must not stop the study, but it must be reported
                r, err = {}, (str(e)[:300] or type(e).__name__)
            runs.append({"trades": r.get("trades") or [], "real_share": real_share(r),
                         "error": None if err is None else f"The replay from {start} failed: {err}"})
    return runs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Where the champion wins and loses in jumpy markets")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    from agent.data import load_prices
    from agent.improve.loop import real_years

    vid, stem = signal_test.champion_file()
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    years = a.years
    if not years:   # begin on the first real-price day, as multi_start does
        from datetime import date
        rough = round((date.today() - FIRST_REAL_DAY).days / 365.25, 4)
        prices = load_prices(universe, years=rough + BACKTEST.warmup_years, source=a.source)
        years = real_years(prices) or rough
    else:
        prices = load_prices(universe, years=years + BACKTEST.warmup_years, source=a.source)
    sc = prices["SPY"]["close"].astype(float)
    idx = pd.DatetimeIndex(sc.index)
    spy = pd.Series(sc.to_numpy(), index=idx.tz_localize(None) if idx.tz is not None else idx)
    job = {"kind": "version", "name": f"champion {vid}", "file": stem, "keep_trades": True}
    runs = _replay(prices, job, years)
    good = [r for r in runs if not r["error"]]
    res = build([tag_trades(r["trades"], spy) for r in good], errors=[r["error"] for r in runs if r["error"]],
                real_shares=[r["real_share"] for r in good])
    print(res["summary"])
    if res["errors"]:
        print(f"WARNING: {len(res['errors'])} of {len(runs)} start date replays failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
