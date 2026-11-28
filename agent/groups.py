"""Which kinds of market suit the models? Backtest the champion and each base model on groups of symbols.

Each group is traded on its own (the models still learn from every symbol), with the same 3-year
walk-forward backtest, costs and risk limits as everything else. All symbols have busy, liquid options.
Research only: the symbols the agent actually trades are still WATCHLIST in agent/config.py.
No AI calls. The champion's code was written by an AI, so every backtest runs in a child process
without any keys, like the improvement loop's evaluations.

    python -m agent.groups --source auto            # writes scores/groups.json
    python -m agent.groups --source synthetic --years 0.5 --models logreg   # quick offline check
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import BACKTEST, ROOT, SCORE_DIR, TRAIN_UNIVERSE, WATCHLIST

GROUPS: dict[str, dict] = {
    "index_funds": {"name": "Broad index funds", "symbols": ["SPY", "QQQ", "IWM", "DIA"],
                    "about": "the whole market in one trade: S&P 500, Nasdaq 100, small companies, Dow"},
    "mega_tech": {"name": "Mega-cap tech", "symbols": ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META"],
                  "about": "the six biggest tech companies"},
    "sectors": {"name": "Sector funds", "symbols": ["XLK", "XLF", "XLE", "XLV", "XLY", "XLI"],
                "about": "one fund per industry: tech, banks, energy, health care, shops, industry"},
    "other_stocks": {"name": "Other big single stocks", "symbols": ["JPM", "COST", "NFLX", "ORCL", "AMD", "AVGO", "TSLA"],
                     "about": "large, well-known companies outside the mega-cap six"},
    "defensive": {"name": "Defensive and alternative funds", "symbols": ["GLD", "TLT", "XLU", "XLP"],
                  "about": "gold, long-term government bonds, utilities, everyday goods: often move differently from tech"},
}
BASE_MODELS = ("logreg", "lightgbm", "trend")
OUT = SCORE_DIR / "groups.json"


def _env() -> dict:
    env = {k: v for k, v in os.environ.items() if not re.search(r"KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL", k, re.I)}
    env["PYTHONPATH"] = str(ROOT)
    return env


def _dev(res: dict) -> dict:
    """Numbers from the walk-forward windows BEFORE the hidden last one (safe to show the planner)."""
    ws = [w for w in res.get("windows") or [] if not w.get("holdout")]
    total, trades, wins, acc_n, acc = 1.0, 0, 0.0, 0, 0.0
    for w in ws:
        total *= 1 + (w.get("total_return") or 0.0)
        t = w.get("trades") or 0
        trades += t
        wins += (w.get("win_rate") or 0.0) * t
        if w.get("accuracy") is not None:
            acc += w["accuracy"]
            acc_n += 1
    return {"dev_score": res.get("dev_score"), "dev_return": round(total - 1, 6) if ws else None,
            "dev_trades": trades, "dev_win_rate": round(wins / trades, 4) if trades else None,
            "dev_accuracy": round(acc / acc_n, 4) if acc_n else None}


def run_one(group: str, model_key: str, prices: dict, years: float | None, model_file: Path | None) -> dict:
    """Backtest one model on one group (called inside the keyless child process)."""
    from .backtest import run_backtest
    from .models import get_model
    from .models.challengers import load_file

    bt = replace(BACKTEST, years=years) if years else BACKTEST
    syms = [s for s in GROUPS[group]["symbols"] if s in prices]
    if not syms:
        return {"group": group, "model": model_key, "error": "no price data for this group"}
    trade = {s: prices[s] for s in syms}
    extra = {s: df for s, df in prices.items() if s not in trade}
    cls = load_file(model_file, model_key) if model_file else get_model(model_key)
    res = run_backtest(trade, model_factory=cls, bt=bt, train_prices=extra)
    f = res["full"]
    return {"group": group, "model": model_key, "symbols": syms, "period": res["period"],
            "return": f.get("total_return"), "worst_dip": f.get("max_drawdown"), "trades": f.get("trades"),
            "win_rate": f.get("win_rate"), "accuracy": f.get("accuracy"), "score": res.get("wf_score"),
            **_dev(res)}


def buy_and_hold(prices: dict, symbols: list[str], years: float) -> float | None:
    """Equal-weight buy-and-hold return of the group's shares over the backtest period."""
    rets = []
    for s in symbols:
        df = prices.get(s)
        if df is None or len(df) < 2:
            continue
        c = df["close"].astype(float)
        c = c.iloc[-int(252 * years):]
        rets.append(c.iloc[-1] / c.iloc[0] - 1)
    return round(float(sum(rets) / len(rets)), 6) if rets else None


def verdict(rows: list[dict]) -> str:
    """One plain-English sentence on which group suits the models best (by average 3-year return)."""
    by_group: dict[str, list] = {}
    for r in rows:
        if r.get("return") is not None:
            by_group.setdefault(r["group"], []).append(r)
    if not by_group:
        return "No results yet."
    avg = {g: sum(x["return"] for x in v) / len(v) for g, v in by_group.items()}
    best, worst = max(avg, key=avg.get), min(avg, key=avg.get)
    top = max(by_group[best], key=lambda r: r["return"])
    top_name = "the current champion" if top.get("is_champion") else top["model"]
    s = (f"{GROUPS[best]['name']} suit these models best: on average the models made {avg[best] * 100:+.1f}% there over "
         f"the test period, and the best was {top_name} at {top['return'] * 100:+.1f}%. ")
    if worst != best:
        s += f"{GROUPS[worst]['name']} suit them least ({avg[worst] * 100:+.1f}% on average)."
    return s


def run(source: str = "auto", years: float | None = None, models=None, out: Path = OUT, workers: int = 4) -> dict:
    from .data import load_prices
    from .events import prefetch_earnings
    from .improve.history import Paths
    from .improve.loop import current_champion

    bt = replace(BACKTEST, years=years) if years else BACKTEST
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE + tuple(s for g in GROUPS.values() for s in g["symbols"])))
    prices = load_prices(universe, years=bt.years + bt.warmup_years, source=source)
    if source != "synthetic":
        prefetch_earnings(list(prices))
    champ_key, champ_file = current_champion(Paths())
    jobs = [(k, None) for k in (models or BASE_MODELS)]
    if not models or "champion" in models:
        jobs = [(champ_key, champ_file)] + [j for j in jobs if j[0] not in (champ_key, "champion")]
    with tempfile.TemporaryDirectory() as tmp:
        pfile = Path(tmp) / "prices.pkl"
        pfile.write_bytes(pickle.dumps(prices))

        def child(job):
            group, (key, file) = job
            o = Path(tmp) / f"{group}_{key}.json"
            cmd = [sys.executable, "-m", "agent.groups", "--worker", "--group", group, "--model", key,
                   "--prices", str(pfile), "--out", str(o)]
            if years:
                cmd += ["--years", str(years)]
            if file:
                cmd += ["--model-file", str(file)]
            try:
                p = subprocess.run(cmd, cwd=ROOT, env=_env(), capture_output=True, text=True, timeout=3 * 3600)
                if o.exists():
                    return json.loads(o.read_text())
                return {"group": group, "model": key, "error": (p.stderr or "no output")[-500:]}
            except subprocess.TimeoutExpired:
                return {"group": group, "model": key, "error": "timed out"}

        rows = list(ThreadPoolExecutor(workers).map(child, [(g, j) for g in GROUPS for j in jobs]))
    for r in rows:
        r["is_champion"] = r.get("model") == champ_key
    result = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "champion": champ_key, "years": bt.years, "traded_now": list(WATCHLIST),
              "groups": {g: {**v, "buy_and_hold": buy_and_hold(prices, [s for s in v["symbols"] if s in prices], bt.years)}
                         for g, v in GROUPS.items()},
              "results": rows, "verdict": verdict(rows)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=str))
    return result


def read(path: Path = OUT) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def for_planner(path: Path = OUT) -> dict | None:
    """Per group and model, dev-window numbers only (the hidden last six months are left out)."""
    d = read(path)
    if not d.get("results"):
        return None
    keep = ("model", "is_champion", "dev_score", "dev_return", "dev_trades", "dev_win_rate", "dev_accuracy")
    out = {"traded_now": d.get("traded_now"), "note": "research only; the traded symbols are fixed for now"}
    for g, info in d.get("groups", {}).items():
        out[g] = {"symbols": info.get("symbols"),
                  "models": [{k: r.get(k) for k in keep} for r in d["results"] if r.get("group") == g and not r.get("error")]}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Backtest the models on groups of symbols")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--models", default=None, help="comma-separated, e.g. champion,logreg (default: champion + all base)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--group")
    ap.add_argument("--model")
    ap.add_argument("--model-file", type=Path, default=None)
    ap.add_argument("--prices", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.worker:
        try:
            r = run_one(a.group, a.model, pickle.loads(a.prices.read_bytes()), a.years, a.model_file)
        except Exception as e:
            r = {"group": a.group, "model": a.model, "error": f"{type(e).__name__}: {e}",
                 "traceback": traceback.format_exc()[-2000:]}
        a.out.write_text(json.dumps(r, default=str))
        return 0
    res = run(a.source, a.years, a.models.split(",") if a.models else None, a.out)
    for r in res["results"]:
        print(r.get("group"), r.get("model"), r.get("return"), r.get("error", ""))
    print(res["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
