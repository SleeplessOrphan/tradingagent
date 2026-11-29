"""Research: earlier champions, drawdown brakes, style switching and overlays (agent/overlays.py), all on the same data and the same gate.

Writes scores/regimes.json (numbers per version, per six-month period, and the gate verdict against the
current champion) and scores/versions.json (their daily money curves for the dashboard chart). It does
not change what is traded: a version that passes is promoted separately through the manual gate.
Every backtest runs in a child process without any keys (the champions' code was written by an AI).

    python -m agent.regimes --source auto
    python -m agent.regimes --source synthetic --years 0.5 --only v7,brake_quick,trailing_20
"""
from __future__ import annotations

import pandas as pd

import argparse
import json
import pickle
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from .config import BACKTEST, IMPROVE, ROOT, SCORE_DIR, TRAIN_UNIVERSE, WATCHLIST

OUT = SCORE_DIR / "regimes.json"
CURVES = SCORE_DIR / "versions.json"
CHALLENGERS = ROOT / "agent" / "models" / "challengers"
VERSIONS = {  # earlier champions: id -> (name, challenger file stem)
    "v5": ("v5: single options, 5-day hold", "c171_single_c040_trailing_volat"),
    "v6": ("v6: v5 without SPY", "c177_nospy_c171_single_c040_tra"),
    "v7": ("v7: v6 + 15-day hold, -50% stop, 35-day options", "c178_exits_c177_nospy_c171_sing"),
    "v8": ("v8: v7 with calls 2% out of the money", "c208_slightly_otm_calls_for_hig"),
    "v9": ("v9: v8 with 2.3% per trade (was 2%)", "c258_scale_risk_per_trade_to_2"),
    # new forecasters with v8's trading rules (Nov 2026)
    "v8_mlp": ("v8 with a small neural network (MLP) instead of LightGBM", "c300_v8_mlp"),
    "v8_catboost": ("v8 with CatBoost instead of LightGBM", "c301_v8_catboost"),
    "v8_ensemble": ("v8 with the average of LightGBM, the MLP and the TFT", "c302_v8_ensemble"),
    "v8_ens2": ("v8 with the average of LightGBM and the MLP", "c303_v8_ens2"),
    "v8_agree": ("v8 trading only when LightGBM and the 3-model average agree", "c304_v8_agree"),
    "v8_cat_agree": ("v8 trading only when LightGBM and CatBoost agree", "c305_v8_cat_agree"),
    "v8_ensemble_brake": ("v8 with the 3-model average + halve bets after a 10% dip", "c306_v8_ensemble_brake"),
    "v8_ensemble_strict": ("v8 with the 3-model average, trading only at 61%+ chance of a rise", "c307_v8_ensemble_strict"),
}


def champion_versions() -> dict[str, tuple[str, str]]:
    """Every promoted version (scores/champion_vN.json), so a new champion can be used as --base without editing
    this file: id -> (name, challenger file stem)."""
    out = {}
    for f in sorted(SCORE_DIR.glob("champion_v*.json"), key=lambda f: int(f.stem[10:]) if f.stem[10:].isdigit() else -1):
        v = f.stem[9:]
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        key = d.get("model_key")
        if v[1:].isdigit() and key and (CHALLENGERS / f"{key}.py").exists():
            out[v] = (f"{v}: {d.get('change') or key}", key)
    return out


for _v, _row in champion_versions().items():
    VERSIONS.setdefault(_v, _row)

BASE = "v7"   # brakes and switches are built on this version
BRAKES = {  # id -> (name, strategy overrides on top of v7)
    "risk25": ("v7 with 2.5% per trade (no brake)", {"risk_per_trade_pct": 0.025}),
    "risk3": ("v7 with 3% per trade (no brake)", {"risk_per_trade_pct": 0.03}),
    "risk4": ("v7 with 4% per trade (no brake)", {"risk_per_trade_pct": 0.04}),
    "risk5": ("v7 with 5% per trade, the contest maximum (no brake)", {"risk_per_trade_pct": 0.05}),
    "brake2": ("Brake: halve bets after a 4% dip, until back above it", {"dd_brake_pct": 0.04, "dd_brake_size": 0.5}),
    "brake25": ("Brake: 2.5% bets, halved after a 5% dip", {"risk_per_trade_pct": 0.025, "dd_brake_pct": 0.05, "dd_brake_size": 0.5}),
    "brake3": ("Brake: 3% bets, halved after a 5% dip", {"risk_per_trade_pct": 0.03, "max_open_positions": 7,
                                                          "dd_brake_pct": 0.05, "dd_brake_size": 0.5}),
    "brake_quick": ("Quick brake: halve after a 5% dip, full size once up 2% off the low",
                    {"dd_brake_pct": 0.05, "dd_brake_size": 0.5, "dd_brake_release": 0.02}),
    "brake_soft": ("Soft brake: three-quarter bets after a 4% dip", {"dd_brake_pct": 0.04, "dd_brake_size": 0.75}),
    "brake_quick25": ("Quick brake with 2.5% bets", {"risk_per_trade_pct": 0.025, "dd_brake_pct": 0.05,
                                                     "dd_brake_size": 0.5, "dd_brake_release": 0.02}),
    "brake_quick3": ("Quick brake with 3% bets", {"risk_per_trade_pct": 0.03, "max_open_positions": 7, "dd_brake_pct": 0.05,
                                                  "dd_brake_size": 0.5, "dd_brake_release": 0.02}),
}


def jobs() -> dict[str, dict]:
    from .styles import SWITCHES

    out = {k: {"kind": "version", "name": n, "file": f} for k, (n, f) in VERSIONS.items()}
    base_file = VERSIONS[BASE][1]
    out.update({k: {"kind": "brake", "name": n, "file": base_file, "strategy": s} for k, (n, s) in BRAKES.items()})
    out.update({k: {"kind": "switch", "name": v[0], "file": base_file, "switch": k} for k, v in SWITCHES.items()})
    out["trend_quick3"] = {"kind": "switch", "name": "Breadth rule + 3% bets with the quick brake", "file": base_file,
                           "switch": "rule_trend", "strategy": BRAKES["brake_quick3"][1]}
    out["trend_smooth_quick3"] = {"kind": "switch", "name": "Smoothed breadth rule + 3% bets with the quick brake",
                                  "file": base_file, "switch": "trend_smooth10", "strategy": BRAKES["brake_quick3"][1]}
    out["cut60_skip55"] = {"kind": "switch", "name": "Breadth over 60% rule + skip likely-wrong calls", "file": base_file,
                           "switch": "trend_cut60", "overlay": "worst_skip55"}
    out["cut60_soft"] = {"kind": "switch", "name": "Breadth over 60% rule + soft brake", "file": base_file,
                         "switch": "trend_cut60", "strategy": BRAKES["brake_soft"][1]}
    out.update({k: {"kind": "train", "name": f"{BASE} learning from the last {n} years only", "file": base_file,
                    "train_years": n} for k, n in TRAIN_LENGTHS.items()})
    from .overlays import OVERLAYS
    out.update({k: {"kind": "overlay", "name": v[0], "file": base_file, "overlay": k} for k, v in OVERLAYS.items()})
    # wider lists with v9's usual amount at risk: at most 4 trades open (v9 trades 4 names, so it never has more),
    # or smaller bets; the extra names only give more choice of the most confident ideas (Nov 29)
    for w in ("wide10", "wide13liq", "wide15", "wide20", "wide30", "wide15_spy200", "wide20_spy200", "liq11", "liq13", "liq11_spy200", "liq13_spy200"):
        out[f"{w}_cap4"] = {"kind": "overlay", "name": OVERLAYS[w][0] + ", at most 4 open (v9's usual risk)",
                            "file": base_file, "overlay": w, "strategy": {"max_open_positions": 4}}
    for w in ("wide15", "wide20"):
        out[f"{w}_r15"] = {"kind": "overlay", "name": OVERLAYS[w][0] + ", 1.5% bets (at most 7.5% at risk)",
                           "file": base_file, "overlay": w, "strategy": {"risk_per_trade_pct": 0.015}}
        out[f"{w}_cap3"] = {"kind": "overlay", "name": OVERLAYS[w][0] + ", at most 3 open",
                            "file": base_file, "overlay": w, "strategy": {"max_open_positions": 3}}
    return out


TRAIN_LENGTHS = {"train2": 2, "train4": 4, "train7": 7, "train10": 10}   # learning-period study (years of history)


def limited_history(cls, years: float):
    """The same model, but each refit learns only from the last `years` years before the refit date
    (the default learns from everything so far: an expanding window)."""
    class Limited(cls):
        def fit(self, data, as_of=None):
            if as_of is not None:
                cut = pd.Timestamp(as_of) - pd.Timedelta(days=int(365.25 * years))
                data = data[data["date"] >= cut]
            return super().fit(data, as_of=as_of)
    Limited.__name__ = Limited.__qualname__ = cls.__name__
    return Limited


def run_one(job: dict, prices: dict, years: float | None, windows: int | None = None) -> dict:
    """One backtest (inside the keyless child process)."""
    from .backtest import run_backtest
    from .models.challengers import load_file
    from .strategy import for_model, resolve

    bt = replace(BACKTEST, years=years) if years else BACKTEST
    cls = load_file(CHALLENGERS / f"{job['file']}.py", job["file"])
    if job.get("train_years"):
        cls = limited_history(cls, job["train_years"])
    ov = None
    if job.get("overlay"):
        from .overlays import make as make_overlay
        ov = make_overlay(job["overlay"])
    more = list(getattr(ov, "trade_extra", ()))           # e.g. sector funds the overlay may also trade
    trade = {s: prices[s] for s in list(WATCHLIST) + more if s in prices}
    usual = set(WATCHLIST + TRAIN_UNIVERSE) | set(getattr(ov, "learn_extra", ()))   # names loaded only for one test stay out of the others
    extra = {s: df for s, df in prices.items() if s not in trade and s in usual}
    strategy, sw = None, None
    if job.get("strategy"):
        strategy, problems = resolve(job["strategy"], base=for_model(cls))
        if problems:
            raise ValueError(problems)
    if job.get("switch"):
        from .styles import make
        sw = make(job["switch"])
    res = run_backtest(trade, model_factory=cls, bt=bt, train_prices=extra, strategy=strategy, switch=sw, overlay=ov, skim=job.get("skim"),
                       windows=windows)
    curve = [[str(d.date()), round(float(v), 2)] for d, v in res["_curve"].items()]
    kept = {}
    if job.get("keep_trades"):   # shadow tracks: the simulated entries and forecasts, for live-vs-simulation checks
        tr, fc = res["_trades"], res["_forecasts"]
        kept["trades"] = [{"date": str(pd.Timestamp(t.entry_date).date()), "symbol": t.symbol, "kind": t.kind,
                           "price": round(float(t.entry_price), 3), "qty": int(t.qty),
                           "exit_date": None if pd.isna(t.exit_date) else str(pd.Timestamp(t.exit_date).date()),
                           "reason": t.reason} for t in tr.itertuples()] if len(tr) else []
        kept["forecasts"] = [{"date": str(pd.Timestamp(r.date).date()), "symbol": r.symbol, "p_up": round(float(r.p_up), 4)}
                             for r in fc.itertuples()] if len(fc) else []
    by_symbol = None
    if more:   # per-symbol forecast accuracy and trade results, for wider-list tests
        by_symbol = {}
        fc, tr = res["_forecasts"], res["_trades"]
        for sym in trade:
            f = fc[(fc["symbol"] == sym) & fc["y"].notna() & ((fc["p_up"] - 0.5).abs() > 1e-9)] if len(fc) else fc
            t = tr[tr["symbol"] == sym] if len(tr) and "symbol" in tr else tr.iloc[0:0]
            by_symbol[sym] = {"calls": int(len(f)),
                              "accuracy": round(float(((f["p_up"] >= 0.5) == f["y"].astype(bool)).mean()), 4) if len(f) else None,
                              "trades": int(len(t)), "pnl": round(float(t["pnl"].sum()), 2) if len(t) else 0.0,
                              "win_rate": round(float((t["pnl"] > 0).mean()), 4) if len(t) else None}
    return {"by_symbol": by_symbol, "full": res["full"], "windows": res["windows"], "wf_score": res["wf_score"], "dev_score": res["dev_score"],
            "period": res["period"], "curve": curve, "skim": res.get("skim"), "chosen": sw.chosen if sw else (__import__("agent.overlays", fromlist=["counts"]).counts(ov) if ov else None), **kept}


def quiet_flags(close: pd.Series) -> pd.Series:
    """The agreed quiet-day test (agent/overlays.quiet_days) on a plain series of SPY closes."""
    import numpy as np
    from .overlays import QUIET
    c = close.astype(float)
    vol = c.pct_change().rolling(QUIET["vol_days"]).std() * np.sqrt(252)
    return (c > c.rolling(QUIET["sma_days"]).mean()) & (c > c.shift(QUIET["up_days"])) & (vol < QUIET["max_vol"])


def quiet_return(curve: list, quiet: pd.Series) -> float | None:
    """Growth earned only on the days after a quiet close (known in advance, so no peeking)."""
    if not curve or quiet.empty:
        return None
    eq = pd.Series({pd.Timestamp(d): v for d, v in curve}).astype(float)
    q = quiet.reindex(eq.index).shift(1).fillna(False).astype(bool)
    r = eq.pct_change().fillna(0)
    return round(float((1 + r[q]).prod() - 1), 4)


def run(source: str = "auto", years: float | None = None, only: list[str] | None = None, workers: int = 4,
        tag: str = "", windows: int | None = None, warmup: float | None = None) -> dict:
    """tag (e.g. "5y") writes scores/regimes_<tag>.json and versions_<tag>.json: an extra view that leaves
    the main 3-year results alone."""
    out_path = SCORE_DIR / f"regimes_{tag}.json" if tag else OUT
    curves_path = SCORE_DIR / f"versions_{tag}.json" if tag else CURVES
    from .data import load_prices
    from .events import prefetch_earnings
    from .improve.loop import _subprocess_env
    from .scoring import gate

    bt = replace(BACKTEST, years=years) if years else BACKTEST
    todo = {k: v for k, v in jobs().items() if not only or k in only or k == BASE}
    wide = []
    if any(v.get("overlay") for v in todo.values()):   # symbols an overlay adds (e.g. the wider stock lists)
        from .overlays import make as make_overlay
        for v in todo.values():
            if v.get("overlay"):
                o = make_overlay(v["overlay"])
                wide += list(getattr(o, "learn_extra", ())) + list(getattr(o, "trade_extra", ()))
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE + tuple(wide)))
    prices = load_prices(universe, years=bt.years + (warmup if warmup is not None else bt.warmup_years), source=source)
    if source != "synthetic":
        prefetch_earnings(list(prices))
        if bt.years + (warmup or 0) > 12:
            from .market import prefetch
            prefetch(years=bt.years + (warmup or 0) + 1)   # VIX etc. for the whole long history
    with tempfile.TemporaryDirectory() as tmp:
        pfile = Path(tmp) / "prices.pkl"
        pfile.write_bytes(pickle.dumps(prices))

        def child(item):
            key, job = item
            jf, o = Path(tmp) / f"{key}.job.json", Path(tmp) / f"{key}.json"
            jf.write_text(json.dumps(job))
            cmd = [sys.executable, "-m", "agent.regimes", "--worker", "--job", str(jf), "--prices", str(pfile), "--out", str(o)]
            if years:
                cmd += ["--years", str(years)]
            if windows:
                cmd += ["--windows", str(windows)]
            try:
                p = subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=3 * 3600)
                r = json.loads(o.read_text()) if o.exists() else {"error": (p.stderr or "no output")[-800:]}
            except subprocess.TimeoutExpired:
                r = {"error": "timed out"}
            return key, {**job, **r}

        results = dict(ThreadPoolExecutor(workers).map(child, todo.items()))
    base = results.get(BASE) or {}
    quiet = pd.Series(dtype=bool)
    if "SPY" in prices:
        sc = prices["SPY"]["close"].astype(float)
        sc.index = pd.DatetimeIndex(sc.index).tz_localize(None) if getattr(sc.index, "tz", None) else pd.DatetimeIndex(sc.index)
        quiet = quiet_flags(sc)
    rows, curves = [], []
    for key, r in results.items():
        row = {"id": key, "kind": r["kind"], "name": r["name"], "strategy": r.get("strategy"), "error": r.get("error"),
               "chosen": r.get("chosen"), **({"by_symbol": r["by_symbol"]} if r.get("by_symbol") else {})}
        if not r.get("error"):
            f = r["full"]
            row.update({"return": f.get("total_return"), "worst_dip": f.get("max_drawdown"), "trades": f.get("trades"),
                        "accuracy": f.get("accuracy"), "accuracy_on_trades": f.get("accuracy_on_trades"),
                        "win_rate": f.get("win_rate"), "score": r.get("wf_score"),
                        "sharpe": f.get("sharpe"), "cagr": f.get("cagr"), "calmar": f.get("calmar"),
                        "profit_factor": f.get("profit_factor"), "recovery_days": f.get("recovery_days"),
                        "quiet_return": quiet_return(r.get("curve"), quiet),
                        "periods": [{"start": w["start"], "end": w["end"], "return": w["total_return"],
                                     "dip": w["max_drawdown"], "score": w["score"], "holdout": w["holdout"]} for w in r["windows"]]})
            if key != BASE and base.get("windows"):
                g = gate(r, base, IMPROVE.gate_margin, IMPROVE.min_windows_won, IMPROVE.holdout_tolerance,
                         IMPROVE.drawdown_tolerance, IMPROVE.window_tolerance)
                row["gate_vs_v7"] = {"passed": g["passed"], "failed": [k for k, ok in g["checks"].items() if not ok],
                                     "worst_window_gap": g["worst_window_gap"], "windows_won": g["windows_won"]}
            curves.append({"id": key, "name": r["name"], "curve": r["curve"][::2] + r["curve"][-1:],
                           "dash": r["kind"] != "version"})
        rows.append(row)
    if only:  # a partial run keeps the earlier results of the versions it did not re-run
        try:
            old = json.loads(out_path.read_text()).get("results") or []
            old_curves = json.loads(curves_path.read_text()).get("versions") or []
        except (OSError, ValueError):
            old, old_curves = [], []
        done = {r["id"] for r in rows}
        rows = [r for r in old if r.get("id") not in done] + rows
        curves = [c for c in old_curves if c.get("id") not in done] + curves
    order = list(jobs())
    rows.sort(key=lambda r: order.index(r["id"]) if r["id"] in order else 999)
    curves.sort(key=lambda c: order.index(c["id"]) if c["id"] in order else 999)
    spy, spy_quiet = [], None
    ref = next((r for r in results.values() if r.get("curve")), None)
    if tag and ref and "SPY" in prices:   # the S&P alongside, over the same (longer) period
        c = prices["SPY"]["close"].astype(float)
        c.index = pd.DatetimeIndex(c.index).tz_localize(None) if getattr(c.index, "tz", None) else pd.DatetimeIndex(c.index)
        c = c[c.index >= pd.Timestamp(ref["curve"][0][0])]
        spy = [[str(d.date()), round(100_000 * v / c.iloc[0], 2)] for d, v in c.items()]
        spy_quiet = quiet_return(spy, quiet)
        spy = spy[::2] + spy[-1:]
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "base": BASE, "years": bt.years,
           "windows": windows, "warmup": warmup, "source": source,
           "results": rows, **({"tag": tag, "spy": spy, "spy_quiet_return": spy_quiet} if tag else {})}
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, default=str))
    curves_path.write_text(json.dumps({"generated_at": out["generated_at"], "versions": curves, "spy": spy}, default=str))
    return out


def regate(path: Path = OUT) -> dict:
    """Re-apply the CURRENT gate settings to saved results (no new backtests), e.g. after a limit changes."""
    from .scoring import gate

    d = json.loads(path.read_text())
    rows = {r["id"]: r for r in d.get("results", [])}

    def as_result(r):
        return {"windows": [{"score": p["score"]} for p in r["periods"]],
                "full": {"max_drawdown": r.get("worst_dip"), "trades": r.get("trades")}}
    base = rows.get(d.get("base", BASE))
    for k, r in rows.items():
        if k == d.get("base", BASE) or r.get("error") or not r.get("periods") or not base:
            continue
        g = gate(as_result(r), as_result(base), IMPROVE.gate_margin, IMPROVE.min_windows_won, IMPROVE.holdout_tolerance,
                 IMPROVE.drawdown_tolerance, IMPROVE.window_tolerance)
        r["gate_vs_v7"] = {"passed": g["passed"], "failed": [c for c, ok in g["checks"].items() if not ok],
                           "worst_window_gap": g["worst_window_gap"], "windows_won": g["windows_won"]}
    d["regated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.write_text(json.dumps(d, indent=1, default=str))
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Backtest earlier champions, drawdown brakes and style switching")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--only", default=None, help="comma-separated ids (v7 is always included)")
    ap.add_argument("--regate", action="store_true", help="re-apply the current gate to saved results")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--job", type=Path)
    ap.add_argument("--prices", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--windows", type=int, default=None)
    ap.add_argument("--base", default=None, help="version the brakes, switches and add-ons are built on (default v7)")
    ap.add_argument("--warmup", type=float, default=None, help="years of history before the replay (default 4)")
    ap.add_argument("--tag", default="", help="write regimes_<tag>.json / versions_<tag>.json instead (e.g. 5y)")
    a = ap.parse_args(argv)
    if a.base:
        global BASE
        BASE = a.base
    if a.regate:
        for r in regate()["results"]:
            print(r["id"], (r.get("gate_vs_v7") or {}).get("passed"), (r.get("gate_vs_v7") or {}).get("failed"))
        return 0
    if a.worker:
        try:
            r = run_one(json.loads(a.job.read_text()), pickle.loads(a.prices.read_bytes()), a.years, a.windows)
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}
        a.out.write_text(json.dumps(r, default=str))
        return 0
    res = run(a.source, a.years, a.only.split(",") if a.only else None, tag=a.tag, windows=a.windows, warmup=a.warmup)
    for r in res["results"]:
        print(r["id"], r.get("return"), r.get("worst_dip"), (r.get("gate_vs_v7") or {}).get("failed"), r.get("error") or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
