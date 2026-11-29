"""Score the real-option-price forecasters (agent/option_models.py) against v9 and the S&P, on REAL option prices.

Every version runs the same 3-year walk-forward backtest as the gate (models refit every 21 days on what was
known then), with single options priced from real Alpaca bars from Jan 2024 (agent/real_options.OptionBook).
Also writes the pattern tables: on the days v9 signals, how did its real option do when options were cheap
or dear, when implied vol was high or low in its own range, and so on.

Results: scores/option_research/ (summary.json, patterns.json, equity_<key>.csv, trades_<key>.csv).
Run (GitHub workflow, needs ALPACA keys):  python -m agent.option_research
Free data, no AI calls.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import SCORE_DIR

OUT = SCORE_DIR / "option_research"


def _half(d: pd.Series) -> pd.Series:
    d = pd.to_datetime(d)
    return d.dt.year.astype(str) + np.where(d.dt.month <= 6, " H1", " H2")


def _bucket_table(df: pd.DataFrame, col: str, q: int = 4) -> list[dict]:
    d = df.dropna(subset=[col, "ret"])
    if len(d) < 4 * q:
        return []
    d = d.assign(b=pd.qcut(d[col], q, duplicates="drop"))
    rows = []
    for b, g in d.groupby("b", observed=True):
        rows.append({"range": f"{b.left:.3g} to {b.right:.3g}", "n": int(len(g)),
                     "avg_return_pct": round(float(g["ret"].mean()) * 100, 1),
                     "median_return_pct": round(float(g["ret"].median()) * 100, 1),
                     "win_rate": round(float((g["ret"] > 0).mean()), 3)})
    return rows


def patterns(fc: pd.DataFrame, outcomes: pd.DataFrame, surface: pd.DataFrame) -> dict:
    """How v9's real options did, split by what the option market said that day."""
    if not len(outcomes) or not len(fc):
        return {}
    fc = fc.copy()
    fc["date"] = pd.to_datetime(fc["date"])
    sig = fc[(fc["p_up"] >= 0.58) | (fc["p_up"] <= 0.42)].copy()
    sig["kind"] = np.where(sig["p_up"] >= 0.58, "call", "put")
    s = surface.copy()
    s["date"] = pd.to_datetime(s["date"])
    out = {"signal_days": int(len(sig)), "note": "every day v9 gave a signal (not only the days it had room to trade); "
           "returns are what that real option made, after 3% slippage each way, traded like v9"}
    o = outcomes.merge(s, on=["symbol", "date"], how="left")
    v9 = o[o["choice"].isin(["call_otm2", "put_otm2"])].merge(sig[["date", "symbol", "kind"]], on=["date", "symbol"])
    v9 = v9[v9["choice"].str[:4] == v9["kind"].str[:4]]
    out["v9_option_on_signal_days"] = {"n": int(len(v9)), "avg_return_pct": round(float(v9["ret"].mean()) * 100, 1),
                                       "win_rate": round(float((v9["ret"] > 0).mean()), 3)}
    out["by"] = {c: _bucket_table(v9, c) for c in ("iv_rv", "iv_rank", "iv30", "iv_chg5", "skew", "pc_volume",
                                                   "atm_range", "call_cost")}
    out["by_half_year"] = {h: {"n": int(len(g)), "avg_return_pct": round(float(g["ret"].mean()) * 100, 1),
                               "median_iv_rv": round(float(g["iv_rv"].median()), 2)}
                           for h, g in v9.groupby(_half(v9["date"]))}
    # strike choice: same signal days, each strike
    calls = o[o["choice"].str.startswith("call")].merge(sig[sig["kind"] == "call"][["date", "symbol"]],
                                                       on=["date", "symbol"])
    out["strike_on_bullish_days"] = {c: {"n": int(len(g)), "avg_return_pct": round(float(g["ret"].mean()) * 100, 1),
                                         "win_rate": round(float((g["ret"] > 0).mean()), 3)}
                                     for c, g in calls.groupby("choice")}
    if len(calls.dropna(subset=["iv_rv"])) > 40:
        calls = calls.dropna(subset=["iv_rv"]).copy()
        calls["dear"] = pd.qcut(calls["iv_rv"], 3, labels=["cheap third", "middle third", "dear third"])
        out["strike_by_option_price"] = {
            str(b): {c: round(float(gg["ret"].mean()) * 100, 1) for c, gg in g.groupby("choice")}
            for b, g in calls.groupby("dear", observed=True)}
    return out


def summarise(res: dict, real_from: str, spy_half: dict) -> dict:
    from .real_options import run_summary

    s = run_summary(res, real_from)
    tr = res["_trades"]
    s["beat_spy_half_years"] = sum(1 for h, v in s["by_half_year"].items() if h in spy_half and v > spy_half[h])
    return s


def main(argv: list[str] | None = None) -> dict:
    from . import market
    from .backtest import run_backtest
    from .config import BACKTEST, TRAIN_UNIVERSE, WATCHLIST
    from .data import load_prices
    from .option_models import V9, V9_KEY, VERSIONS
    from .option_surface import load_factors, load_outcomes, load_surface, open_book
    from .real_options import AlpacaOptions, _max_dd, _period_profit, raw_factors

    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", default=",".join(VERSIONS))
    ap.add_argument("--years", type=float, default=3.0)
    ap.add_argument("--real-from", default="2024-01-02")
    args = ap.parse_args(argv)

    bt = replace(BACKTEST, years=args.years)
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    allp = load_prices(universe, years=bt.years + bt.warmup_years)
    trade = {s: allp[s] for s in WATCHLIST}
    extra = {s: df for s, df in allp.items() if s not in WATCHLIST}
    from .events import prefetch_earnings
    prefetch_earnings(list(allp))
    try:
        market.prefetch()
    except Exception as exc:  # noqa: BLE001
        print(f"::warning::market data unavailable ({exc!r})")
    factors = raw_factors(WATCHLIST, trade) or load_factors()
    client = AlpacaOptions() if os.environ.get("ALPACA_API_KEY") else None
    book = open_book(factors, client=client, bt=bt, start=args.real_from)
    OUT.mkdir(parents=True, exist_ok=True)

    runs = {"v9": V9}
    runs.update({k: VERSIONS[k] for k in args.versions.split(",") if k in VERSIONS})
    results, summary = {}, {"generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                            "what": "3-year walk-forward backtest, single options priced from REAL Alpaca option "
                                    "bars from Jan 2024; every version is v9 plus one change", "versions": {}}
    spy = allp["SPY"]["close"]
    for key, factory in runs.items():
        t0 = time.time()
        for k in book.stats:
            book.stats[k] = 0
        if hasattr(factory, "counts"):
            factory.counts = {}
        try:
            res = run_backtest(trade, model_factory=factory, bt=bt, train_prices=extra, book=book)
        finally:
            book.save()
        results[key] = res
        if "spy" not in summary:
            c = res["_curve"]
            px = spy.reindex(c.index).ffill()
            hold = bt.starting_equity * px / px.iloc[0]
            halves = {}
            for y in sorted({d.year for d in hold.index if d >= pd.Timestamp(args.real_from)}):
                for h, (a, b) in enumerate((("01-01", "06-30"), ("07-01", "12-31"))):
                    v = _period_profit(hold, f"{y}-{a}", f"{y}-{b}")
                    if v is not None:
                        halves[f"{y} H{h + 1}"] = v
            summary["spy"] = {"profit_since_real_data": _period_profit(hold, args.real_from, str(hold.index[-1].date())),
                              "max_drawdown": _max_dd(hold), "by_half_year": halves}
        entry = summarise(res, args.real_from, summary["spy"]["by_half_year"])
        entry["book"] = dict(book.stats)
        entry["signals"] = dict(getattr(factory, "counts", {}) or {})
        entry["runtime_seconds"] = round(time.time() - t0, 1)
        summary["versions"][key] = entry
        res["_curve"].rename("equity").to_csv(OUT / f"equity_{key}.csv", index_label="date")
        tr = res["_trades"].drop(columns=["params"], errors="ignore")
        tr.to_csv(OUT / f"trades_{key}.csv", index=False)
        print(key, json.dumps({k: entry[k] for k in ("profit_since_real_data", "max_drawdown_since_real_data",
                                                       "trades_since_real_data", "by_half_year")}), flush=True)
    base = summary["versions"]["v9"]
    for key, e in summary["versions"].items():
        e["vs_v9"] = {h: round(v - base["by_half_year"].get(h, 0), 2) for h, v in e["by_half_year"].items()}
        e["half_years_worse_than_v9_by_over_2k"] = [h for h, v in e["vs_v9"].items() if v < -2000]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    pat = patterns(results["v9"]["_forecasts"], load_outcomes(), load_surface())
    (OUT / "patterns.json").write_text(json.dumps(pat, indent=1, default=str))
    print(json.dumps(pat, indent=1, default=str)[:6000])
    return summary


if __name__ == "__main__":
    main()
