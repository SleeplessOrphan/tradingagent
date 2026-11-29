"""Stress tests for the champion (robustness point 3): does it survive when things go worse than planned?

Scenarios (each a full backtest of the champion on the same data, in a keyless child process, because the
champion's code was written by an AI):
  - normal:          the usual backtest (3 years), for comparison;
  - prices_2x:       twice the slippage on every entry and exit (worse fills);
  - options_dearer:  options cost 25% more (implied vol x 1.25);
  - missed_fills:    a quarter of the entries never fill (chosen at random, the same each run);
  - all_bad:         all three at once;
  - long_history:    the normal rules over 7 years, so the crash periods below are included.
Crash periods are read from the long-history run: the COVID crash (Feb-Apr 2020), the 2022 bear market,
the August 2024 sell-off and the April 2025 tariff crash, each next to the S&P 500 (SPY) over the same days.

Writes scores/stress.json. Run by .github/workflows/stress.yml (weekly and by hand), free GitHub time, no AI.

    python -m agent.stress --source auto
    python -m agent.stress --source synthetic --years 0.5 --only normal,prices_2x
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import BACKTEST, RISK, ROOT, SCORE_DIR, TRAIN_UNIVERSE, WATCHLIST

OUT = SCORE_DIR / "stress.json"
CHALLENGERS = ROOT / "agent" / "models" / "challengers"
LONG_YEARS = 7.0
SCENARIOS = {
    "normal": ("Normal backtest", {}),
    "prices_2x": ("Fills twice as bad (2x slippage)", {"slippage_x": 2.0}),
    "options_dearer": ("Options 25% dearer", {"iv_x": 1.25}),
    "missed_fills": ("A quarter of entries never fill", {"miss": 0.25}),
    "all_bad": ("All three at once", {"slippage_x": 2.0, "iv_x": 1.25, "miss": 0.25}),
    "long_history": (f"Normal rules over {LONG_YEARS:g} years (includes the crashes)", {"years": LONG_YEARS}),
}
CRASHES = {
    "covid_2020": ("COVID crash", "2020-02-19", "2020-04-30"),
    "bear_2022": ("2022 bear market", "2022-01-03", "2022-10-14"),
    "selloff_2024": ("August 2024 sell-off", "2024-07-10", "2024-08-30"),
    "tariffs_2025": ("April 2025 tariff crash", "2025-03-25", "2025-05-15"),
}


class MissFills:
    """Overlay: drops a share of entries, chosen by a hash of (day, symbol) so every run drops the same ones."""
    only_extra = False

    def __init__(self, share: float):
        self.share = share
        self.missed = 0

    def setup(self, strategy, data):
        self.base = strategy

    def observe(self, i, day, forecasts, rows):
        pass

    def extra(self, i, day, forecasts):
        return []

    def adjust(self, i, day, fc):
        h = int(hashlib.sha256(f"{pd.Timestamp(day).date()}|{fc.symbol}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        if h < self.share:
            self.missed += 1
            return None
        return fc


def champion() -> tuple[str, str | None]:
    """(model key, challenger file stem or None for a built-in model)."""
    key = json.loads((SCORE_DIR / "champion.json").read_text()).get("model_key")
    return key, (key if (CHALLENGERS / f"{key}.py").exists() else None)


def run_one(job: dict, prices: dict) -> dict:
    """One backtest (inside the keyless child process)."""
    from .backtest import run_backtest

    if job.get("file"):
        from .models.challengers import load_file
        cls = load_file(CHALLENGERS / f"{job['file']}.py", job["file"])
    else:
        from .models import get_model
        cls = get_model(job["key"])
    s = job.get("settings") or {}
    if "cap" in s or "stop" in s:   # a different daily loss guard (config.GuardLimits) for this run only
        from . import config
        config.GUARD = replace(config.GUARD, max_open_risk_pct=s.get("cap", config.GUARD.max_open_risk_pct),
                               stop_pct=s.get("stop", config.GUARD.stop_pct))
    bt = replace(BACKTEST, years=s.get("years") or job.get("years") or BACKTEST.years,
                 slippage_pct=BACKTEST.slippage_pct * s.get("slippage_x", 1.0),
                 iv_multiplier=BACKTEST.iv_multiplier * s.get("iv_x", 1.0))
    ov = MissFills(s["miss"]) if s.get("miss") else None
    trade = {k: prices[k] for k in WATCHLIST if k in prices}
    extra = {k: df for k, df in prices.items() if k not in trade}
    res = run_backtest(trade, model_factory=cls, bt=bt, train_prices=extra, overlay=ov)
    curve = res["_curve"]
    out = {"full": res["full"], "period": res["period"], "missed": getattr(ov, "missed", 0),
           "worst_day": float(curve.pct_change().min()) if len(curve) > 1 else None,
           "curve": [[str(d.date()), round(float(v), 2)] for d, v in curve.items()][::3]}
    if s.get("years"):
        out["crashes"] = crash_table(curve, prices.get("SPY"))
    return out


def _span(series: pd.Series, a: str, b: str) -> dict | None:
    s = series[(series.index >= pd.Timestamp(a)) & (series.index <= pd.Timestamp(b))]
    if len(s) < 5:
        return None
    before = series[series.index < pd.Timestamp(a)]
    if len(before):
        s = pd.concat([before.iloc[-1:], s])
    return {"return": round(float(s.iloc[-1] / s.iloc[0] - 1), 4),
            "dip": round(float((s / s.cummax() - 1).min()), 4)}


def crash_table(curve: pd.Series, spy_df: pd.DataFrame | None) -> dict:
    spy = None
    if spy_df is not None:
        spy = spy_df["close"].astype(float)
        spy.index = pd.DatetimeIndex(spy.index).tz_localize(None) if getattr(spy.index, "tz", None) else pd.DatetimeIndex(spy.index)
    out = {}
    for k, (name, a, b) in CRASHES.items():
        mine = _span(curve, a, b)
        out[k] = {"name": name, "from": a, "to": b, "ours": mine, "spy": _span(spy, a, b) if spy is not None else None}
    return out


def verdicts(results: dict) -> dict:
    """Plain-English verdict per scenario: does the champion still make money and stay inside the limits?"""
    base = (results.get("normal") or {}).get("full") or {}
    out = {}
    for k, r in results.items():
        if r.get("error"):
            out[k] = f"did not run: {r['error'][:200]}"
            continue
        f = r["full"]
        if not f.get("trades"):
            out[k] = "made no trades in this test"
            continue
        ret, dd = f.get("total_return") or 0.0, f.get("max_drawdown") or 0.0
        alive = ret > 0
        keeps = (ret / base["total_return"]) if base.get("total_return") else None
        text = f"{ret:+.0%} return, worst dip {dd:.0%}"
        if keeps is not None and not k.startswith(("normal", "long_history")):
            text += f" (keeps {keeps:.0%} of the normal profit)"
        if (r.get("worst_day") or 0) <= -RISK.daily_loss_stop_pct:
            text += f"; worst day {r['worst_day']:.1%} is beyond the contest's {RISK.daily_loss_stop_pct:.0%} daily limit"
        out[k] = ("survives: " if alive else "LOSES MONEY: ") + text
    return out


def with_caps(scen: dict, caps: list[str]) -> dict:
    """Each scenario once per open-risk cap ("0.06") or with the daily loss guard turned off ("off")."""
    out = {}
    for k, (name, st) in scen.items():
        for c in caps:
            if c == "off":
                out[f"{k}@off"] = (f"{name}, no daily loss guard", {**st, "cap": 1.0, "stop": 1.0})
            else:
                out[f"{k}@{c}"] = (f"{name}, open risk capped at {float(c):.0%}", {**st, "cap": float(c)})
    return out


def run(source: str = "auto", years: float | None = None, only: list[str] | None = None, workers: int = 3,
        caps: list[str] | None = None) -> dict:
    from .data import load_prices
    from .improve.loop import _subprocess_env

    key, file = champion()
    want = {k: v for k, v in SCENARIOS.items() if not only or k in only}
    if caps:
        want = with_caps(want, caps)
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    base_years = years or BACKTEST.years
    prices = load_prices(universe, years=base_years + BACKTEST.warmup_years, source=source)
    long_years = max([v[1].get("years", 0) for v in want.values()] + [0])
    long_prices = None
    if long_years > base_years:
        # Alpaca's free history is too short for 7 years plus the warm-up the model learns from, so the
        # long run uses yfinance (as the 12-year study does) with VIX etc. fetched for the whole period.
        long_src = "yfinance" if source == "auto" else source
        for attempt in range(3):   # yfinance's own cache sometimes reports "database is locked": try again
            try:
                long_prices = load_prices(universe, years=long_years + BACKTEST.warmup_years, source=long_src,
                                          use_cache=False)
                break
            except RuntimeError as exc:
                print(f"long price history failed (try {attempt + 1}): {exc}")
                if attempt == 2:
                    raise
                import time
                time.sleep(20)
        if source != "synthetic":
            from .market import prefetch
            prefetch(years=long_years + BACKTEST.warmup_years + 1)
    if source != "synthetic":
        from .events import prefetch_earnings
        prefetch_earnings(list(prices))
    with tempfile.TemporaryDirectory() as tmp:
        pfile = Path(tmp) / "prices.pkl"
        pfile.write_bytes(pickle.dumps(prices))
        lfile = Path(tmp) / "prices_long.pkl"
        if long_prices is not None:
            lfile.write_bytes(pickle.dumps(long_prices))

        def child(item):
            sk, (name, settings) = item
            pf = lfile if settings.get("years") and long_prices is not None else pfile
            job = {"key": key, "file": file, "settings": settings, "years": years}
            jf, o = Path(tmp) / f"{sk}.job.json", Path(tmp) / f"{sk}.json"
            jf.write_text(json.dumps(job))
            cmd = [sys.executable, "-m", "agent.stress", "--worker", "--job", str(jf), "--prices", str(pf), "--out", str(o)]
            try:
                p = subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=3 * 3600)
                r = json.loads(o.read_text()) if o.exists() else {"error": (p.stderr or "no output")[-800:]}
            except subprocess.TimeoutExpired:
                r = {"error": "timed out"}
            return sk, {"name": name, "settings": settings, **r}

        results = dict(ThreadPoolExecutor(workers).map(child, want.items()))
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "champion": key,
           "source": source, "years": years or BACKTEST.years, "scenarios": results, "verdicts": verdicts(results)}
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    (OUT.with_name("stress_caps.json") if caps else OUT).write_text(json.dumps(out, indent=1, default=str))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Champion stress tests")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--caps", default="", help="compare open-risk caps, e.g. off,0.25,0.08,0.06,0.05")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--job"), ap.add_argument("--prices"), ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.worker:
        job = json.loads(Path(a.job).read_text())
        prices = pickle.loads(Path(a.prices).read_bytes())
        Path(a.out).write_text(json.dumps(run_one(job, prices), default=str))
        return 0
    res = run(a.source, a.years, [x for x in a.only.split(",") if x] or None, a.workers,
              [x for x in a.caps.split(",") if x] or None)
    for k, v in res["verdicts"].items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
