"""Daily entry point, run by GitHub Actions shortly after the US open.

  python -m agent.run_daily                 # reconcile, close due spreads, open new ones
  python -m agent.run_daily --mode manage   # reconcile and close due spreads only
  python -m agent.run_daily --dry-run       # do everything except send orders
  python -m agent.run_daily --dry-run --source synthetic   # offline, no keys needed
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from datetime import date

from . import log, portfolio
from .config import LIVE_TRAIN_YEARS, RISK, STRATEGY, TRAIN_UNIVERSE, WATCHLIST
from .data import load_prices
from .model import build_dataset
from .models import get_model, live_key, load_or_train
from .portfolio import Spread
from .risk import check_trade, daily_loss_hit, must_close
from .strategy import decide, exit_reason, for_model, max_loss_per_share, risk_fraction

# the contest ceiling as a strategy, for the check made before any model is loaded
RISK_CEILING = STRATEGY.__class__(daily_loss_stop_pct=RISK.daily_loss_stop_pct)

DONE_FAILED = {"canceled", "cancelled", "expired", "rejected", "done_for_day", "suspended"}


def reconcile(broker, spreads: list[Spread], today: date) -> None:
    held = broker.option_position_symbols()
    for s in spreads:
        if s.status == "pending" and s.order_id:
            st = broker.order_status(s.order_id)
            if st == "filled":
                s.status = "open"
                fill = broker.order_fill_price(s.order_id)
                if fill:
                    s.entry_debit = fill
                log.append("trades", {**_row(s), "action": "filled", "price": s.entry_debit, "status": st})
            elif st in DONE_FAILED:
                s.status = "cancelled"
                log.append("trades", {**_row(s), "action": "not filled", "status": st})
        elif s.status == "closing" and s.close_order_id:
            st = broker.order_status(s.close_order_id)
            if st == "filled":
                s.status, s.closed_on = "closed", today.isoformat()
                log.append("trades", {**_row(s), "action": "closed", "status": st,
                                      "price": broker.order_fill_price(s.close_order_id),
                                      "reason": s.close_reason})
            elif st in DONE_FAILED:
                s.status = "open"  # try again
        elif s.status == "open" and s.long_symbol not in held:
            s.status, s.closed_on, s.close_reason = "closed", today.isoformat(), "legs no longer held"
            log.append("trades", {**_row(s), "action": "gone", "reason": s.close_reason})


def live_strategy():
    """The strategy of the model that trades (its own `strategy` settings, within the contest ceilings)."""
    try:
        return for_model(get_model(live_key()))
    except Exception as exc:  # never let a broken model file stop exits
        log.event(f"could not load the live model's strategy ({exc!r}); using defaults", "warn")
        return STRATEGY


def manage_exits(broker, spreads: list[Spread], today: date, dry_run: bool, params=None) -> None:
    params = params or live_strategy()
    for s in spreads:
        if s.status != "open":
            continue
        reason = must_close(s.days_to_expiry(today), s.trading_days_held(today), s.hold_days or params.hold_days, RISK)
        if not reason and (s.profit_take_pct or s.stop_loss_pct) and hasattr(broker, "spread_value"):
            try:
                v = broker.spread_value(s.long_symbol, s.short_symbol, s.structure)
            except Exception as exc:
                v = None
                log.event(f"no quote for {s.symbol} spread: {exc!r}", "warn")
            if v is not None:
                reason = exit_reason(s.structure, s.entry_debit, v, s.width, s.profit_take_pct, s.stop_loss_pct)
        if not reason:
            continue
        if dry_run:
            log.event(f"[dry-run] would close {s.symbol} {s.kind} spread: {reason}")
            continue
        s.close_order_id = broker.close_spread(s.long_symbol, s.short_symbol, s.qty, f"close-{s.id}-{today}")
        s.status, s.close_reason = "closing", reason
        log.append("trades", {**_row(s), "action": "close", "order_id": s.close_order_id,
                              "status": "submitted", "reason": reason})


def forecasts(source: str):
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    prices = load_prices(universe, years=LIVE_TRAIN_YEARS, source=source)
    if source != "synthetic":
        from .events import prefetch_earnings
        prefetch_earnings(list(prices))
    key = live_key()
    params = for_model(get_model(key))
    data = build_dataset(prices, params.horizon_days)
    last_date = data["date"].max()
    model = load_or_train(key, data, as_of=last_date)
    log.event(f"model: {model.name}/{model.version}")
    latest = data[data["symbol"].isin(WATCHLIST)].sort_values("date").groupby("symbol").tail(1)
    stale = latest[(last_date - latest["date"]).dt.days > 5]
    if len(stale):
        log.event(f"stale data for {list(stale['symbol'])}, skipping them", "warn")
        latest = latest.drop(stale.index)
    fcs = model.forecast(latest)
    for fc in fcs:
        log.append("forecasts", {"date": fc.date.date(), "symbol": fc.symbol, "p_up": round(fc.p_up, 4),
                                 "direction": fc.direction, "confidence": round(fc.confidence, 4),
                                 "model": f"{model.name}/{model.version}", "model_key": key})
    closes = {s: float(prices[s]["close"].iloc[-1]) for s in WATCHLIST if s in prices}
    return fcs, closes, params, key


def open_new(broker, spreads, acct, source: str, dry_run: bool, today: date) -> None:
    if daily_loss_hit(acct.equity, acct.last_equity, RISK, RISK_CEILING):
        log.event("daily loss stop hit: no new trades today", "warn")
        return
    fcs, closes, params, key = forecasts(source)
    if daily_loss_hit(acct.equity, acct.last_equity, RISK, params):
        log.event("strategy's daily loss stop hit: no new trades today", "warn")
        return
    opened = 0
    for fc in sorted(fcs, key=lambda f: -f.confidence):
        if opened >= params.max_new_trades_per_day:
            break
        spot = broker.latest_price(fc.symbol) if broker else closes[fc.symbol]
        idea = decide(fc, spot, params)
        if idea is None:
            continue
        act = portfolio.active(spreads)
        holding = any(s.symbol == fc.symbol for s in act)
        if broker is None:
            log.event(f"[dry-run, no broker] idea: {idea.structure} {idea.kind} spread on {idea.symbol} "
                      f"(p_up={fc.p_up:.3f}, buy ~{idea.long_strike_target:.2f}, sell ~{idea.short_strike_target:.2f})")
            continue
        q = broker.find_spread(idea, spot, params)
        if q is None:
            log.event(f"no usable option chain for {fc.symbol}", "warn")
            continue
        width = abs(q.short_strike - q.long_strike)
        limit = q.limit_price()
        if idea.structure == "single":
            bad = limit <= 0 or limit > params.max_premium_pct * spot
        elif idea.structure == "debit":
            bad = limit <= 0 or limit > params.max_debit_to_width * width
        else:
            bad = limit <= 0 or limit < params.min_credit_to_width * width or limit >= width
        if bad:
            log.event(f"skip {fc.symbol}: {idea.structure} {limit} vs width {width}")
            continue
        gate = check_trade(acct.equity, acct.last_equity, len(act), max_loss_per_share(idea.structure, limit, width),
                           holding, params=params, risk_pct=risk_fraction(fc.p_up, params),
                           open_risk=sum(s.max_loss for s in act))
        if not gate.allowed:
            log.append("trades", {"action": "blocked", "symbol": fc.symbol, "kind": idea.kind,
                                  "structure": idea.structure, "price": limit, "reason": gate.reason})
            continue
        s = Spread(fc.symbol, idea.kind, q.long_symbol, q.short_symbol, q.long_strike, q.short_strike,
                   q.expiry.isoformat(), gate.qty, limit, today.isoformat(), structure=idea.structure,
                   hold_days=params.hold_days, profit_take_pct=params.profit_take_pct,
                   stop_loss_pct=params.stop_loss_pct, model_key=key)
        if dry_run:
            log.event(f"[dry-run] would open {gate.qty}x {s.symbol} {s.structure} {s.kind} spread "
                      f"buy {s.long_strike} / sell {s.short_strike} exp {s.expiry} @ {limit}")
            continue
        s.order_id = broker.open_spread(q, gate.qty, limit, f"open-{s.id}")
        spreads.append(s)
        opened += 1
        log.append("trades", {**_row(s), "action": "open", "price": limit, "status": "submitted",
                              "reason": f"p_up={fc.p_up:.3f}"})


def _row(s: Spread) -> dict:
    return {"symbol": s.symbol, "kind": s.kind, "structure": s.structure, "long_symbol": s.long_symbol,
            "short_symbol": s.short_symbol, "expiry": s.expiry, "qty": s.qty, "order_id": s.order_id,
            "spread_id": s.id, "model_key": s.model_key}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["trade", "manage"], default="trade")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="run even if the market is closed")
    ap.add_argument("--source", default="auto")
    args = ap.parse_args(argv)
    today = date.today()

    try:
        has_keys = bool(os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"))
        if not has_keys and not args.dry_run:
            log.event("ALPACA_API_KEY / ALPACA_SECRET_KEY not set", "error")
            return 1
        broker = None
        if has_keys:
            from .broker import AlpacaBroker
            broker = AlpacaBroker()
            if not args.force and not broker.market_open():
                log.event("market closed, nothing to do")
                return 0

        spreads = portfolio.load()
        if broker:
            reconcile(broker, spreads, today)
            acct = broker.account()
            manage_exits(broker, spreads, today, args.dry_run)
        else:
            from .broker import Account
            acct = Account(100_000.0, 100_000.0, 100_000.0, 100_000.0)

        day_pnl = (acct.equity / acct.last_equity - 1) if acct.last_equity else 0.0
        log.append("balances", {"equity": acct.equity, "cash": acct.cash, "last_equity": acct.last_equity,
                                "day_pnl_pct": round(day_pnl * 100, 3),
                                "open_positions": len(portfolio.active(spreads))})
        marker = portfolio.PATH.with_name("last_trade_run.txt")
        if args.mode == "trade":
            already = marker.exists() and marker.read_text().strip() == today.isoformat()
            if already and not args.force:
                log.event("entries already ran today; only exits were checked")
            else:
                open_new(broker, spreads, acct, args.source, args.dry_run, today)
                if not args.dry_run:
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.write_text(today.isoformat())
        if not args.dry_run:
            portfolio.save(spreads)
        log.event(f"run finished ({args.mode}{', dry-run' if args.dry_run else ''})")
        return 0
    except Exception as exc:
        log.event(f"run failed: {exc!r}", "error")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
