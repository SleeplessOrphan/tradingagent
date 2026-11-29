"""Evaluate one challenger against the champion, in a separate process.

The loop runs this as a subprocess with an empty set of secrets (no AI or Alpaca keys) and a
time limit, because the challenger's code was written by an AI. Prices are handed over as a
pickle file written by the parent, so the child needs no network access.

    python -m agent.improve.evaluate --challenger-file F --key K --champion-key C \
        --prices prices.pkl --out result.json [--years 3]

Writes result.json with the runtime checks, and both models' backtest results on the same data
(full period, each walk-forward window, the holdout window), plus equity, trades and forecasts CSVs.
"""
from __future__ import annotations

import argparse
import json
import pickle

import pandas as pd
import traceback
from dataclasses import replace
from pathlib import Path

from ..backtest import run_backtest
from ..config import BACKTEST, WATCHLIST
from ..model import build_dataset
from ..models import get_model
from ..models.challengers import load_file
from ..strategy import for_model
from . import guards


def _public(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def evaluate(challenger_file: Path, key: str, champion_key: str, prices: dict, years: float | None,
             equity_dir: Path | None = None, champion_file: Path | None = None) -> dict:
    bt = replace(BACKTEST, years=years) if years else BACKTEST
    trade = {s: prices[s] for s in WATCHLIST if s in prices}
    extra = {s: df for s, df in prices.items() if s not in trade}
    out: dict = {"key": key, "champion_key": champion_key, "checks": {}}

    cls = load_file(challenger_file, key)

    # runtime checks on the traded symbols, at a date ~60% through the history
    data = build_dataset(trade, for_model(cls).horizon_days)
    dates = sorted(data["date"].unique())
    as_of = dates[int(len(dates) * 0.6)]
    for name, fn in (("determinism", guards.determinism_check), ("lookahead", guards.lookahead_check)):
        problem = fn(cls, data, as_of)
        out["checks"][name] = {"passed": problem is None, "detail": problem}
        if problem:
            out["failed_check"] = name
            return out

    champ_cls = load_file(champion_file, champion_key) if champion_file else get_model(champion_key)
    for role, factory in (("champion", champ_cls), ("challenger", cls)):
        res = run_backtest(trade, model_factory=factory, bt=bt, train_prices=extra)
        out[role] = _public(res)
        if equity_dir is not None:
            equity_dir.mkdir(parents=True, exist_ok=True)
            res["_curve"].rename("equity").to_csv(equity_dir / f"{role}_equity.csv", index_label="date")
            res["_trades"].to_csv(equity_dir / f"{role}_trades.csv", index=False)
            res["_forecasts"].to_csv(equity_dir / f"{role}_forecasts.csv", index=False)
    # real option prices this keyless process could not look up: the loop downloads them and evaluates again
    from ..real_options import shared_book
    book = shared_book(bt) if getattr(bt, "option_prices", "model") == "real" else None
    if book is not None and book.client is None:
        out["wanted"] = book.wanted_unique()
    return out


STRUCTURES = ("debit", "credit", "single")


def compare_structures(model_key: str, prices: dict, years: float | None, model_file: Path | None = None) -> dict:
    """The same model and settings, trading each structure in turn: debit spread, credit spread, single option.
    Shows side by side whether the forecasts would make more money with a different kind of trade."""
    from ..strategy import for_model

    bt = replace(BACKTEST, years=years) if years else BACKTEST
    trade = {s: prices[s] for s in WATCHLIST if s in prices}
    extra = {s: df for s, df in prices.items() if s not in trade}
    cls = load_file(model_file, model_key) if model_file else get_model(model_key)
    base = for_model(cls)
    out = {"model_key": model_key, "own_structure": base.structure, "results": {}}
    from ..strategy import CREDIT_PROFIT_TAKE

    for st in STRUCTURES:
        s = replace(base, structure=st)
        if st == "credit" and base.structure != "credit" and s.profit_take_pct is None:
            s = replace(s, profit_take_pct=CREDIT_PROFIT_TAKE)   # the credit default exits
        res = run_backtest(trade, model_factory=cls, strategy=s, bt=bt, train_prices=extra)
        curve = res["_curve"]
        weekly = curve.iloc[::5]
        if weekly.index[-1] != curve.index[-1]:
            weekly = pd.concat([weekly, curve.iloc[-1:]])
        out["results"][st] = {"full": res["full"], "windows": res["windows"], "wf_score": res["wf_score"],
                              "period": res["period"],
                              "curve": [[str(d.date()), round(float(v), 2)] for d, v in weekly.items()]}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenger-file", required=True, type=Path)
    ap.add_argument("--key", required=True)
    ap.add_argument("--champion-key", required=True)
    ap.add_argument("--prices", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--years", type=float, default=None)
    ap.add_argument("--champion-file", type=Path, default=None, help="champion is a promoted challenger file")
    ap.add_argument("--structures", action="store_true",
                    help="instead: backtest the champion with each trade structure and write that to --out")
    args = ap.parse_args(argv)
    prices = pickle.loads(args.prices.read_bytes())
    if args.structures:
        try:
            result = compare_structures(args.champion_key, prices, args.years, args.champion_file)
        except Exception as e:
            result = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
        args.out.write_text(json.dumps(result, indent=1, default=str))
        return 0
    try:
        result = evaluate(args.challenger_file, args.key, args.champion_key, prices, args.years,
                          equity_dir=args.out.parent, champion_file=args.champion_file)
    except Exception as e:  # report, never crash silently: the loop logs this as a failed attempt
        result = {"key": args.key, "error": f"{type(e).__name__}: {e}",
                  "traceback": traceback.format_exc()[-3000:]}
    args.out.write_text(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
