"""Calibration check: when the model says "70% chance of up", is it right about 70% of the time?

Forecasts are grouped by how confident they were (the chance given for the direction the model leaned),
and each group's claimed confidence is compared with how often that direction actually happened.
  - live:      forecasts logged by the paper-trading runs (logs/ and logs/account2/), scored once their
               horizon has passed, using daily closes;
  - backtest:  the champion's simulated forecasts (scores/champion_backtest/forecasts.csv, outcome column y).
Writes scores/calibration.json. Run nightly by the last trading run of the day. No AI calls.

    python -m agent.calibration --source auto
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LOG_DIR, SCORE_DIR, STRATEGY, WATCHLIST

BINS = [0.5, 0.55, 0.6, 0.65, 0.7, 1.0001]
OUT = SCORE_DIR / "calibration.json"


def _read(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()
    except (pd.errors.EmptyDataError, ValueError):
        return pd.DataFrame()


def table(p_up: pd.Series, y: pd.Series) -> dict:
    """Per confidence band: count, claimed confidence, how often right. Plus overall numbers."""
    d = pd.DataFrame({"p": p_up.astype(float), "y": y.astype(float)}).dropna()
    no_view = int((d["p"] - 0.5).abs().lt(1e-9).sum())
    d = d[(d["p"] - 0.5).abs() >= 1e-9]      # exactly 50% = the model chose to have no opinion
    if d.empty:
        return {"n": 0, "bands": [], "no_view": no_view}
    d["conf"] = np.maximum(d["p"], 1 - d["p"])
    d["right"] = ((d["p"] >= 0.5) == (d["y"] >= 0.5)).astype(float)
    d["band"] = pd.cut(d["conf"], BINS, right=False)
    bands = []
    for b, g in d.groupby("band", observed=True):
        bands.append({"band": f"{b.left:.0%}-{min(b.right, 1):.0%}", "n": int(len(g)),
                      "claimed": round(float(g["conf"].mean()), 4), "actual": round(float(g["right"].mean()), 4)})
    gap = sum(abs(x["claimed"] - x["actual"]) * x["n"] for x in bands) / len(d)
    brier = float(((d["p"] - d["y"]) ** 2).mean())
    return {"n": int(len(d)), "claimed": round(float(d["conf"].mean()), 4), "actual": round(float(d["right"].mean()), 4),
            "gap": round(gap, 4), "brier": round(brier, 4), "bands": bands, "no_view": no_view}


def live_outcomes(forecasts: pd.DataFrame, prices: dict, horizon: int) -> pd.DataFrame:
    """Add y (1 = closed higher `horizon` trading days later) to logged forecasts whose horizon has passed."""
    rows = []
    for _, r in forecasts.iterrows():
        df = prices.get(r["symbol"])
        if df is None:
            continue
        c = df["close"].astype(float)
        idx = c.index.normalize()
        d = pd.Timestamp(r["date"]).normalize()
        pos = idx.searchsorted(d)
        if pos >= len(c) or idx[pos] != d or pos + horizon >= len(c):
            continue
        rows.append({**r.to_dict(), "y": float(c.iloc[pos + horizon] > c.iloc[pos])})
    return pd.DataFrame(rows)


def verdict(t: dict) -> str:
    if not t.get("n"):
        return "No scored forecasts yet."
    c, a = t["claimed"], t["actual"]
    if abs(c - a) <= 0.02:
        how = "about as often as it claims"
    elif a < c:
        how = f"less often than it claims (overconfident by {(c - a) * 100:.0f} points)"
    else:
        how = f"more often than it claims (too cautious by {(a - c) * 100:.0f} points)"
    return f"On average it says it is {c:.0%} sure and is right {a:.0%} of the time: {how}. ({t['n']} forecasts)"


def build(prices: dict | None = None, log_dir: Path = LOG_DIR, score_dir: Path = SCORE_DIR) -> dict:
    out: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    bt = _read(score_dir / "champion_backtest" / "forecasts.csv")
    if not bt.empty and "y" in bt:
        out["backtest"] = table(bt["p_up"], bt["y"])
        out["backtest"]["verdict"] = verdict(out["backtest"])
    champ = json.loads((score_dir / "champion.json").read_text()) if (score_dir / "champion.json").exists() else {}
    horizon = (champ.get("strategy") or {}).get("horizon_days", STRATEGY.horizon_days)
    for name, d in (("live", log_dir), ("live_account2", log_dir / "account2")):
        fc = _read(d / "forecasts.csv")
        if fc.empty or prices is None:
            continue
        fc = fc.drop_duplicates(["date", "symbol", "model_key"] if "model_key" in fc else ["date", "symbol"], keep="last")
        scored = live_outcomes(fc, prices, horizon)
        t = table(scored["p_up"], scored["y"]) if len(scored) else {"n": 0, "bands": []}
        t["waiting"] = int(len(fc) - len(scored))
        t["verdict"] = verdict(t)
        out[name] = t
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nightly calibration check")
    ap.add_argument("--source", default="auto")
    a = ap.parse_args(argv)
    prices = None
    try:
        from .data import load_prices
        prices = load_prices(WATCHLIST, years=0.5, source=a.source, use_cache=False)
    except Exception as e:  # backtest part still works
        print("prices unavailable:", e)
    res = build(prices)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v.get("verdict") for k, v in res.items() if isinstance(v, dict)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
