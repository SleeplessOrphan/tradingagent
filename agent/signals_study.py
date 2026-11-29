"""Study: do unusual public signals (agent/signals.py) improve the champion on real option prices?

    python -m agent.signals_study --offset 0           # one start date: v9 and every add-on
    python -m agent.signals_study --merge              # combine scores/signals_study_s*.json

Same machinery as agent.regimes (each backtest in a keyless child process, real option prices from the saved
cache from 2 Jan 2024 on). Start dates follow the promotion check: 0, 2, 5, 10, 15 trading days after the first
real-price day. Each line is also cut into calendar quarters, labelled jumpy / smooth / flat by the S&P alone
(agent.quarter_blocks). Also: politician-following ETFs (NANC, KRUZ) against the S&P, and what NVDA did after
each public release of Trump's trade disclosures. Research only: nothing here changes what is traded.
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import ROOT, SCORE_DIR, TRAIN_UNIVERSE, WATCHLIST
from .quarter_blocks import block, kind, quarters

BASE_FILE = "c258_scale_risk_per_trade_to_2"     # v9, the champion
OFFSETS = (0, 2, 5, 10, 15)


def _tz(s: pd.Series) -> pd.Series:
    s = s.copy()
    idx = pd.DatetimeIndex(s.index)
    s.index = idx.tz_localize(None) if idx.tz is not None else idx
    return s.astype(float).sort_index()


def _real_share(p: dict | None) -> float | None:
    p = p or {}
    n = p.get("trades_in_real_period") or 0
    return round(p.get("trades_real_priced", 0) / n, 3) if n else None


def by_kind(curve: list, spy: pd.Series) -> dict:
    s = pd.Series({pd.Timestamp(d): float(v) for d, v in curve}).sort_index()
    out = {"flat": [], "smooth": [], "jumpy": []}
    rows = []
    for q in quarters(s.index):
        b = block(s, q)
        if b:
            k = kind(spy, q)
            rows.append({"quarter": str(q), "kind": k["kind"], "pct": b["pct"], "change": b["change"]})
            out[k["kind"]].append(b["change"])
    return {"quarters": rows, **{k: {"blocks": len(v), "won": sum(x > 0 for x in v), "change": round(sum(v), 2)}
                                 for k, v in out.items()}}


def run_start(offset: int, only: list[str] | None = None, workers: int = 4, source: str = "auto") -> dict:
    from .data import load_prices
    from .events import prefetch_earnings
    from .improve.loop import _subprocess_env, real_years
    from .signals import SIGNALS

    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    from .config import BACKTEST
    prices = load_prices(universe, years=BACKTEST.years + BACKTEST.warmup_years, source=source)   # as the loop's gate
    prefetch_earnings(list(prices))
    y0 = real_years(prices)
    years = round(y0 - offset / 252, 4)
    ids = [k for k in SIGNALS if not only or k in only]
    jobs = {"v9": {"kind": "version", "name": "v9 (champion), unchanged", "file": BASE_FILE, "keep_trades": True}}
    jobs.update({k: {"kind": "overlay", "name": SIGNALS[k][0], "file": BASE_FILE, "overlay": k, "keep_trades": True}
                 for k in ids})
    spy = _tz(prices["SPY"]["close"])
    with tempfile.TemporaryDirectory() as tmp:
        pf = Path(tmp) / "prices.pkl"
        pf.write_bytes(pickle.dumps(prices))

        def child(item):
            key, job = item
            jf, o = Path(tmp) / f"{key}.job.json", Path(tmp) / f"{key}.json"
            jf.write_text(json.dumps(job))
            cmd = [sys.executable, "-m", "agent.regimes", "--worker", "--job", str(jf), "--prices", str(pf),
                   "--out", str(o), "--years", str(years)]
            try:
                p = subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=3 * 3600)
                r = json.loads(o.read_text()) if o.exists() else {"error": (p.stderr or "no output")[-800:]}
            except subprocess.TimeoutExpired:
                r = {"error": "timed out"}
            print(key, "done", r.get("error", "")[:200], flush=True)
            return key, {**job, **r}

        results = dict(ThreadPoolExecutor(workers).map(child, jobs.items()))
    rows = []
    for key, r in results.items():
        row = {"id": key, "name": r["name"], "error": r.get("error")}
        if not r.get("error"):
            f = r["full"]
            tr = r.get("trades") or []
            row.update({"return": f.get("total_return"), "worst_dip": f.get("max_drawdown"), "trades": f.get("trades"),
                        "win_rate": f.get("win_rate"), "real_share": _real_share(r.get("pricing")),
                        "pricing": r.get("pricing"), "spy_return": r.get("spy_return"), "counts": r.get("chosen"),
                        "period": r.get("period"), "by_kind": by_kind(r["curve"], spy),
                        "curve": r["curve"][::3] + r["curve"][-1:],
                        "trade_list": tr})
        rows.append(row)
    path = SCORE_DIR / f"signals_study_s{offset}.json"
    if only and path.exists():      # a partial re-run keeps the other add-ons' earlier results
        done = {r["id"] for r in rows}
        rows = [r for r in json.loads(path.read_text()).get("results", []) if r["id"] not in done] + rows
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "offset": offset,
           "years": years, "source": source, "results": rows}
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=str))
    return out


def side_checks(source: str = "auto") -> dict:
    """Politician-following ETFs and Trump's NVDA disclosures, on plain share prices (no options)."""
    import yfinance as yf
    from .signals import SIG_DIR
    out: dict = {}
    try:
        px = yf.download(["NANC", "KRUZ", "SPY", "QQQ", "NVDA", "AAPL"], start="2023-02-01", auto_adjust=True,
                         progress=False)["Close"]
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    px.index = pd.DatetimeIndex(px.index).tz_localize(None) if px.index.tz is not None else px.index
    px = px.dropna(axis=1, how="all")
    rets = {}
    for start in ("2023-02-08", "2024-01-02"):
        p = px[px.index >= start]
        rets[start] = {c: round(float(p[c].dropna().iloc[-1] / p[c].dropna().iloc[0] - 1), 4)
                       for c in p.columns if p[c].notna().sum() > 1}
    out["etf_total_returns"] = rets
    q = []
    spy = px["SPY"].dropna()
    for qq in quarters(spy[spy.index >= "2024-01-01"].index):
        k = kind(spy, qq)
        row = {"quarter": str(qq), "kind": k["kind"]}
        for c in ("NANC", "KRUZ", "SPY", "QQQ"):
            b = block(px[c].dropna(), qq) if c in px and px[c].notna().sum() > 1 else None
            row[c] = b["pct"] if b else None
        q.append(row)
    out["etf_quarters"] = q
    pt = pd.read_csv(SIG_DIR / "politician_trades.csv") if (SIG_DIR / "politician_trades.csv").exists() else pd.DataFrame()
    after = []
    for pub in sorted(set(pt.get("public_date", []))):
        t0 = px.index[px.index > pd.Timestamp(pub)]
        if not len(t0):
            continue
        i0 = px.index.get_loc(t0[0])
        row = {"public_date": pub, "first_trading_day": str(t0[0].date())}
        for h in (5, 10, 20, 40):
            j = min(i0 + h, len(px) - 1)
            row[f"NVDA_{h}d"] = round(float(px["NVDA"].iloc[j] / px["NVDA"].iloc[i0 - 1] - 1), 4)
            row[f"QQQ_{h}d"] = round(float(px["QQQ"].iloc[j] / px["QQQ"].iloc[i0 - 1] - 1), 4)
        after.append(row)
    out["trump_disclosures_nvda"] = after
    (SCORE_DIR / "signals_side.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def merge() -> dict:
    files = sorted(SCORE_DIR.glob("signals_study_s*.json"))
    starts = [json.loads(f.read_text()) for f in files]
    table: dict = {}
    for s in starts:
        res = {r["id"]: r for r in s["results"]}
        base = res.get("v9") or {}
        for k, r in res.items():
            if r.get("error") or base.get("error") or "return" not in base:
                table.setdefault(k, {"name": r["name"], "starts": []})["starts"].append({"offset": s["offset"], "error": r.get("error")})
                continue
            row = {"offset": s["offset"], "return": r["return"], "v9_return": base["return"],
                   "delta": round(r["return"] - base["return"], 4), "dip": r["worst_dip"], "v9_dip": base["worst_dip"],
                   "real_share": r["real_share"], "trades": r["trades"], "counts": r.get("counts"),
                   "kind_delta": {kk: round(r["by_kind"][kk]["change"] - base["by_kind"][kk]["change"], 2)
                                  for kk in ("flat", "smooth", "jumpy")}}
            table.setdefault(k, {"name": r["name"], "starts": []})["starts"].append(row)
    summary = []
    for k, t in table.items():
        ok = [x for x in t["starts"] if "delta" in x]
        if not ok:
            summary.append({"id": k, "name": t["name"], "error": t["starts"][0].get("error") if t["starts"] else "none"})
            continue
        n = len(ok)
        summary.append({"id": k, "name": t["name"], "starts": n,
                        "avg_return": round(sum(x["return"] for x in ok) / n, 4),
                        "avg_v9": round(sum(x["v9_return"] for x in ok) / n, 4),
                        "avg_delta": round(sum(x["delta"] for x in ok) / n, 4),
                        "beat_v9": sum(x["delta"] > 0.002 for x in ok),
                        "worst_dip": max(x["dip"] for x in ok), "v9_worst_dip": max(x["v9_dip"] for x in ok),
                        "min_real_share": min((x["real_share"] or 0) for x in ok),
                        "kind_delta_avg": {kk: round(sum(x["kind_delta"][kk] for x in ok) / n, 0)
                                           for kk in ("flat", "smooth", "jumpy")},
                        "detail": t["starts"]})
    summary.sort(key=lambda r: -(r.get("avg_delta") or -9))
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "offsets": [s["offset"] for s in starts], "summary": summary}
    (SCORE_DIR / "signals_study.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=int, default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--side", action="store_true")
    a = ap.parse_args(argv)
    if a.side:
        print(json.dumps(side_checks(a.source), indent=1, default=str)[:4000])
    if a.offset is not None:
        out = run_start(a.offset, a.only.split(",") if a.only else None, a.workers, a.source)
        for r in out["results"]:
            print(r["id"], r.get("return"), r.get("worst_dip"), r.get("real_share"), r.get("counts"), (r.get("error") or "")[:200])
    if a.merge:
        for r in merge()["summary"]:
            print(r["id"], r.get("avg_delta"), r.get("beat_v9"), r.get("min_real_share"), r.get("kind_delta_avg"), r.get("error") or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
