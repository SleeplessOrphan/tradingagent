"""Walk-forward backtest over the past N years.

How it avoids look-ahead:
  - the model is refit every `retrain_every` days using only rows whose label
    (the close `horizon` days later) was already known on the refit date;
  - a forecast made from day d's close is traded at day d+1's open;
  - option prices are estimated with Black-Scholes from trailing realised vol.

Models learn from the wider TRAIN_UNIVERSE but only WATCHLIST symbols are traded.

Run:  python -m agent.backtest [--models logreg,lightgbm,tft] [--source auto|alpaca|yfinance|synthetic]
                               [--save-champion]
With several models, each is backtested on the same data and the best one on the
locked test period (score = return - 0.5 x |max drawdown|, ties -> lower drawdown) is champion.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import scoring
from .config import (BACKTEST, RISK, SCORE_DIR, STRATEGY, TRAIN_UNIVERSE, WATCHLIST, BacktestParams,
                     RiskLimits, StrategyParams)
from .data import load_prices
from .model import Forecast, ForecastModel, build_dataset
from .models import MODEL_KEYS, get_model
from .pricing import vertical_price
from .risk import check_trade, must_close
from .strategy import decide, round_strikes


@dataclass
class SimTrade:
    symbol: str
    kind: str
    long_k: float
    short_k: float
    expiry: pd.Timestamp
    qty: int
    entry_date: pd.Timestamp
    entry_idx: int
    entry_price: float
    p_up: float
    exit_date: pd.Timestamp | None = None
    exit_price: float | None = None
    reason: str = ""

    @property
    def pnl(self) -> float:
        return ((self.exit_price or 0.0) - self.entry_price) * 100 * self.qty


def _iv(vol20: float, bt: BacktestParams) -> float:
    if not np.isfinite(vol20):
        vol20 = 0.25
    return max(vol20 * bt.iv_multiplier, bt.iv_floor)


def _value(t: SimTrade, spot: float, date: pd.Timestamp, vol: float, bt: BacktestParams) -> float:
    days = max((t.expiry - date).days, 0)
    v = vertical_price(spot, t.long_k, t.short_k, days / 365.0, bt.risk_free_rate, vol, t.kind)
    return min(v, abs(t.short_k - t.long_k))


def run_backtest(
    prices: dict[str, pd.DataFrame],
    model_factory=ForecastModel,
    strategy: StrategyParams = STRATEGY,
    risk: RiskLimits = RISK,
    bt: BacktestParams = BACKTEST,
    train_prices: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """prices: the symbols to trade. train_prices: extra symbols the model may learn from."""
    prices = {s: df for s, df in prices.items()}
    learn = {**(train_prices or {}), **prices}
    data = build_dataset(learn, strategy.horizon_days)
    retrain_every = getattr(model_factory, "retrain_every", bt.retrain_every)
    all_dates = sorted(set().union(*[df.index for df in prices.values()]))
    all_dates = pd.DatetimeIndex(all_dates)
    n_window = int(252 * bt.years)
    window = all_dates[-n_window:] if len(all_dates) > n_window else all_dates
    feat = {s: g.set_index("date") for s, g in data.groupby("symbol") if s in prices}

    equity = bt.starting_equity
    cash = bt.starting_equity
    open_trades: list[SimTrade] = []
    closed: list[SimTrade] = []
    curve: list[tuple[pd.Timestamp, float]] = []
    fc_rows: list[dict] = []
    model = None
    last_fit = -10**9
    pending: list[Forecast] = []  # forecasts from yesterday's close, traded today

    for i, day in enumerate(window):
        bars = {s: df.loc[day] for s, df in prices.items() if day in df.index}

        # --- today's open: exits first, then entries from yesterday's forecasts
        def vol_for(sym: str) -> float:
            f = feat[sym]
            prev = f.loc[:day].iloc[:-1] if day in f.index else f.loc[:day]
            return _iv(float(prev["vol_20"].iloc[-1]) if len(prev) else np.nan, bt)

        still_open = []
        for t in open_trades:
            if t.symbol not in bars:
                still_open.append(t)
                continue
            dte = (t.expiry - day).days
            reason = must_close(dte, i - t.entry_idx, strategy.hold_days, risk)
            if reason:
                v = _value(t, float(bars[t.symbol]["open"]), day, vol_for(t.symbol), bt)
                t.exit_price = v * (1 - bt.slippage_pct)
                t.exit_date, t.reason = day, reason
                cash += t.exit_price * 100 * t.qty
                closed.append(t)
            else:
                still_open.append(t)
        open_trades = still_open

        # mark-to-market at the open for the risk gate
        mtm_open = sum(
            _value(t, float(bars[t.symbol]["open"]), day, vol_for(t.symbol), bt) * 100 * t.qty
            for t in open_trades if t.symbol in bars
        )
        equity_open = cash + mtm_open
        start_of_day = curve[-1][1] if curve else bt.starting_equity

        for fc in sorted(pending, key=lambda f: -abs(f.p_up - 0.5)):
            if fc.symbol not in bars:
                continue
            spot = float(bars[fc.symbol]["open"])
            idea = decide(fc, spot, strategy)
            if idea is None:
                continue
            long_k, short_k = round_strikes(idea, spot)
            expiry = day + pd.Timedelta(days=strategy.target_dte)
            vol = vol_for(fc.symbol)
            mid = vertical_price(spot, long_k, short_k, strategy.target_dte / 365.0,
                                 bt.risk_free_rate, vol, idea.kind)
            debit = mid * (1 + bt.slippage_pct)
            if debit > strategy.max_debit_to_width * abs(short_k - long_k):
                continue
            gate = check_trade(
                equity_open, start_of_day, len(open_trades), debit,
                already_holding_symbol=any(t.symbol == fc.symbol for t in open_trades),
                limits=risk,
            )
            for row in fc_rows:
                if row["date"] == fc.date and row["symbol"] == fc.symbol:
                    row["traded"] = gate.allowed
            if not gate.allowed:
                continue
            t = SimTrade(fc.symbol, idea.kind, long_k, short_k, expiry, gate.qty,
                         day, i, debit, fc.p_up)
            cash -= debit * 100 * gate.qty
            open_trades.append(t)

        # --- today's close: mark equity, then forecast for tomorrow
        mtm = sum(
            _value(t, float(prices[t.symbol].loc[:day]["close"].iloc[-1]), day,
                   _iv(float(feat[t.symbol].loc[:day]["vol_20"].iloc[-1]), bt), bt) * 100 * t.qty
            for t in open_trades
        )
        equity = cash + mtm
        curve.append((day, equity))

        if model is None or i - last_fit >= retrain_every:
            model = model_factory().fit(data, as_of=day)
            last_fit = i
        today_rows = data[(data["date"] == day) & data["symbol"].isin(list(prices))]
        pending = model.forecast(today_rows) if len(today_rows) else []
        for fc, (_, r) in zip(pending, today_rows.iterrows()):
            fc_rows.append({"date": day, "symbol": fc.symbol, "p_up": fc.p_up,
                            "y": r["y"], "traded": False})

    # close anything still open at the last close
    last = window[-1]
    for t in open_trades:
        spot = float(prices[t.symbol].loc[:last]["close"].iloc[-1])
        t.exit_price = _value(t, spot, last, _iv(float(feat[t.symbol].loc[:last]["vol_20"].iloc[-1]), bt), bt)
        t.exit_date, t.reason = last, "end of backtest"
        closed.append(t)

    curve_s = pd.Series({d: v for d, v in curve}).sort_index()
    fc_df = pd.DataFrame(fc_rows)
    tr_df = pd.DataFrame([{**t.__dict__, "pnl": t.pnl} for t in closed])
    if tr_df.empty:
        tr_df = pd.DataFrame(columns=["pnl", "entry_date"])

    lock_start = window[-bt.locked_test_days] if len(window) > bt.locked_test_days else window[0]
    full = scoring.metrics(curve_s, fc_df, tr_df)
    locked = scoring.metrics(
        curve_s[curve_s.index >= lock_start],
        fc_df[fc_df["date"] >= lock_start] if len(fc_df) else fc_df,
        tr_df[pd.to_datetime(tr_df["entry_date"]) >= lock_start] if len(tr_df) else tr_df,
    )
    # pre-lock period: everything before the locked test period (overfitting check in the gate)
    prelock = scoring.metrics(
        curve_s[curve_s.index < lock_start],
        fc_df[fc_df["date"] < lock_start] if len(fc_df) else fc_df,
        tr_df[pd.to_datetime(tr_df["entry_date"]) < lock_start] if len(tr_df) else tr_df,
    )
    # return in each third of the locked period (consistency check in the gate)
    lc = curve_s[curve_s.index >= lock_start]
    cuts = [lc.iloc[int(len(lc) * k / 3)] if k < 3 else lc.iloc[-1] for k in range(4)] if len(lc) >= 6 else []
    locked_thirds = [round(float(cuts[k + 1] / cuts[k] - 1), 6) for k in range(3)] if cuts else []
    return {
        "model": f"{model_factory.name}/{model_factory.version}",
        "model_key": getattr(model_factory, "key", model_factory.name),
        "symbols": list(prices),
        "train_symbols": sorted(learn),
        "period": [str(window[0].date()), str(window[-1].date())],
        "locked_test_period": [str(lock_start.date()), str(window[-1].date())],
        "full": full,
        "locked": locked,
        "prelock": prelock,
        "locked_thirds": locked_thirds,
        "score": scoring.score(full),
        "locked_score": scoring.score(locked),
        "_curve": curve_s,
        "_trades": tr_df,
        "_forecasts": fc_df,
    }


def rank_key(res: dict) -> tuple:
    """Higher locked score first; ties go to the smaller drawdown (contest tie-break)."""
    return (res["locked_score"], res["locked"].get("max_drawdown") or 0.0)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Walk-forward backtest")
    ap.add_argument("--models", default=",".join(MODEL_KEYS), help="comma-separated: " + ",".join(MODEL_KEYS))
    ap.add_argument("--source", default="auto", help="auto | alpaca | yfinance | synthetic")
    ap.add_argument("--save-champion", action="store_true", help="save the best model as champion")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--years", type=float, default=None, help="override replay length (quick checks)")
    args = ap.parse_args(argv)

    import time
    from dataclasses import replace

    bt = replace(BACKTEST, years=args.years) if args.years else BACKTEST
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    allp = load_prices(universe, years=bt.years + bt.warmup_years, source=args.source)
    trade = {s: allp[s] for s in WATCHLIST}
    extra = {s: df for s, df in allp.items() if s not in WATCHLIST}

    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for key in keys:
        t0 = time.time()
        res = run_backtest(trade, model_factory=get_model(key), bt=bt, train_prices=extra)
        res["data_source"] = args.source
        res["runtime_seconds"] = round(time.time() - t0, 1)
        results[key] = res
        res["_curve"].rename("equity").to_csv(SCORE_DIR / f"backtest_equity_{key}.csv", index_label="date")
        res["_trades"].to_csv(SCORE_DIR / f"backtest_trades_{key}.csv", index=False)
        print(f"{key}: score={res['score']} locked_score={res['locked_score']} "
              f"acc={res['full']['accuracy']:.3f} dd={res['full'].get('max_drawdown', 0):.3f} "
              f"trades={res['full']['trades']} ({res['runtime_seconds']}s)")

    public = {k: {f: v for f, v in r.items() if not f.startswith("_")} for k, r in results.items()}
    best = max(results, key=lambda k: rank_key(results[k]))
    from datetime import datetime, timezone
    comparison = {"generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                  "ranked_by": "locked_score, then lower max drawdown",
                  "ranking": sorted(results, key=lambda k: rank_key(results[k]), reverse=True),
                  "best": best, "results": public}
    (SCORE_DIR / "comparison.json").write_text(json.dumps(comparison, indent=2, default=str))
    print(json.dumps(comparison, indent=2, default=str))
    if args.save_champion:
        if args.source == "synthetic":
            print("refusing to save a champion from synthetic data")
        else:
            print("champion:", best, "->", scoring.save_champion(public[best], args.version))
            from .improve.history import record_champion
            record_champion(public[best], args.version, change=f"best of backtest comparison ({', '.join(keys)})")
    return results


if __name__ == "__main__":
    main()
