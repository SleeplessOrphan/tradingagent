"""Drift watch (robustness point 6): is each model still right as often as it used to be?

For every model and stock, the share of recent forecasts whose direction was right, next to that stock's
long-run rate. A forecast of exactly 50% is the model saying "no view" and is left out.
  - live:     forecasts logged by the paper accounts, scored once their horizon has passed;
  - backtest: the champion's simulated forecasts (scores/champion_backtest/forecasts.csv).
A stock is flagged when its last WINDOW scored forecasts were right less than LOW of the time (with at least
MIN_N scored), or DROP points below its own long-run rate. Writes scores/drift.json. Warns only: it does not
change any trade. No AI calls.

    python -m agent.drift --source auto
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import LOG_DIR, SCORE_DIR, STRATEGY, WATCHLIST

OUT = SCORE_DIR / "drift.json"
WINDOW = 20      # recent forecasts per stock
MIN_N = 10       # need at least this many scored to judge
LOW = 0.40       # flagged if right less than 40% of the time recently
DROP = 0.15      # or 15 points below its own long-run rate


def _read(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()
    except (pd.errors.EmptyDataError, ValueError):
        return pd.DataFrame()


def table(df: pd.DataFrame, window: int = WINDOW) -> list[dict]:
    """df: columns date, symbol, p_up, y (and optionally model_key). One row per (model, symbol)."""
    if df.empty or "y" not in df:
        return []
    d = df.dropna(subset=["p_up", "y"]).copy()
    d = d[(d["p_up"].astype(float) - 0.5).abs() > 1e-9]
    if d.empty:
        return []
    d["right"] = ((d["p_up"].astype(float) >= 0.5) == (d["y"].astype(float) >= 0.5)).astype(float)
    d["date"] = pd.to_datetime(d["date"])
    if "model_key" not in d:
        d["model_key"] = ""
    out = []
    for (mk, sym), g in d.sort_values("date").groupby(["model_key", "symbol"]):
        recent = g.tail(window)
        rate, longrun = float(recent["right"].mean()), float(g["right"].mean())
        n = int(len(recent))
        flag = None
        if n >= MIN_N and rate < LOW:
            flag = f"right only {rate:.0%} of the last {n}"
        elif n >= MIN_N and len(g) >= 2 * window and rate < longrun - DROP:
            flag = f"right {rate:.0%} recently vs {longrun:.0%} usually"
        out.append({"model": mk or "champion", "symbol": sym, "recent_n": n, "recent_right": round(rate, 3),
                    "longrun_n": int(len(g)), "longrun_right": round(longrun, 3),
                    "since": str(recent["date"].min().date()), "flag": flag})
    return out


def build(prices: dict | None = None, log_dir: Path = LOG_DIR, score_dir: Path = SCORE_DIR) -> dict:
    from .calibration import live_outcomes

    out: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "rules": {"window": WINDOW, "min_n": MIN_N, "low": LOW, "drop": DROP}}
    bt = _read(score_dir / "champion_backtest" / "forecasts.csv")
    out["backtest"] = table(bt)
    champ = json.loads((score_dir / "champion.json").read_text()) if (score_dir / "champion.json").exists() else {}
    horizon = (champ.get("strategy") or {}).get("horizon_days", STRATEGY.horizon_days)
    for name, d in (("live", log_dir), ("live_account2", log_dir / "account2"), ("live_account3", log_dir / "account3")):
        fc = _read(d / "forecasts.csv")
        if fc.empty or prices is None:
            continue
        keys = ["date", "symbol", "model_key"] if "model_key" in fc else ["date", "symbol"]
        fc = fc.drop_duplicates(keys, keep="last")
        scored = live_outcomes(fc, prices, horizon)
        out[name] = table(scored) if len(scored) else []
    flags = []
    for part in ("live", "live_account2", "live_account3", "backtest"):
        for r in out.get(part) or []:
            if r["flag"]:
                flags.append(f"{'Live' if part.startswith('live') else 'Backtest'} {r['model']} {r['symbol']}: {r['flag']}")
    out["flags"] = flags
    out["verdict"] = ("No drift: every model and stock is right about as often as usual." if not flags else
                      f"{len(flags)} warning(s): " + "; ".join(flags[:6]))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Per-model hit-rate drift watch")
    ap.add_argument("--source", default="auto")
    a = ap.parse_args(argv)
    prices = None
    try:
        from .data import load_prices
        prices = load_prices(WATCHLIST, years=0.5, source=a.source, use_cache=False)
    except Exception as e:  # the backtest part still works
        print("prices unavailable:", e)
    res = build(prices)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(res["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
