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
import re
import traceback
from datetime import date, datetime, timezone

from . import fills, gapwatch, guard, health, log, portfolio
from .config import LIVE_TRAIN_YEARS, LOG_DIR, RISK, STATE_DIR, STRATEGY, TRAIN_UNIVERSE, WATCHLIST
from .data import completed_bars, load_prices
from .model import build_dataset
from .models import get_model, live_key, load_or_train
from .portfolio import Spread
from .risk import check_trade, daily_loss_hit, must_close
from .strategy import decide, exit_reason, peak_and_bounce, for_model, max_loss_per_share, risk_fraction

# the contest ceiling as a strategy, for the check made before any model is loaded
RISK_CEILING = STRATEGY.__class__(daily_loss_stop_pct=RISK.daily_loss_stop_pct)

# Account 1 trades the plain champion. Account 2 (a second free paper account) trades the same champion
# with an AI judge checking each new trade first (agent/judge.py). Set by main().
# RUNNER_UP (agent/runner_up.py) can make an account trade the runner-up instead; not used at the moment.
RUNNER_UP: dict | None = None
JUDGE = False
DEBATE = False   # three AIs vote on each trade (agent/debate.py); account 3 ran this until 1 Dec 2026, now unused
# Account 3 since 1 Dec 2026 (Kirsten chose it): the champion at 5% per trade with NO brakes, i.e. the live twin of
# the "5% per trade, no brakes" practice line. Its own run only: no -4% close-all guard, no drawdown brake.
# Accounts 1 and 2 keep every brake. Set by main().
NO_BRAKES = False
NO_BRAKES_ACCOUNT = 3
NO_BRAKES_RISK = 0.05   # the contest's per-trade maximum (config.RISK still caps it)
PRICES: dict = {}     # the latest daily bars, for the judge's briefing
FRESHNESS: dict | None = None   # set by forecasts(): newest bar and stale-symbol count, for the health check
# Account 1 records each trade it places in today's plan (agent/plan.py); account 2 copies only those.
PLAN_ENTRIES: list | None = None
SAVE_AS_WE_GO = False  # set by main() for real runs: write positions.json after every order, not only at the end
# Stocks the champion stood aside from today on purpose (v11's crash-search rule): symbol -> reason. Set by forecasts().
STOOD_ASIDE: dict[str, str] = {}
# The most an AI review can scale a bet by (judge 1.5x; debate 1.25x), for the size check made before paying for it
AI_MAX_MULT = 1.5


def persist(spreads) -> None:
    """Save the positions file now, so a crash later in the run cannot make the bot forget an order."""
    if SAVE_AS_WE_GO:
        try:
            portfolio.save(spreads)
        except Exception as exc:
            log.event(f"could not save positions: {exc!r}", "error")


def model_key() -> str:
    return RUNNER_UP["model_key"] if RUNNER_UP else live_key()


def model_cls(key: str):
    if RUNNER_UP:
        from .runner_up import load
        return load(RUNNER_UP)
    return get_model(key)


def skip(fc, reason: str, stage: str) -> None:
    """Record why a forecast did not become a trade (shown on the dashboard)."""
    log.append("skips", {"date": getattr(fc, "date", None) and fc.date.date(), "symbol": getattr(fc, "symbol", None),
                         "p_up": None if fc is None else round(fc.p_up, 4), "model_key": model_key(),
                         "stage": stage, "reason": reason})


def why_no_idea(fc, params) -> str:
    if params.down_threshold < fc.p_up < params.up_threshold:
        return (f"not sure enough: {fc.p_up:.0%} chance of up, needs at least {params.up_threshold:.0%} "
                f"or at most {params.down_threshold:.0%}")
    return f"signal points the way this strategy does not trade ({params.direction.replace('_', ' ')})"


DONE_FAILED = {"canceled", "cancelled", "expired", "rejected", "done_for_day", "suspended"}


def _filled_qty(broker, order_id: str) -> int:
    try:
        return int(broker.order_filled_qty(order_id)) if hasattr(broker, "order_filled_qty") else 0
    except Exception:
        return 0


def _held_positions(broker) -> dict[str, tuple[int, float]]:
    """{option symbol: (signed qty, avg price)}; falls back to symbols only for simple brokers."""
    if hasattr(broker, "option_positions"):
        return broker.option_positions()
    return {sym: (0, 0.0) for sym in broker.option_position_symbols()}


OCC = re.compile(r"^([A-Z.]{1,6})(\d{6})([CP])(\d{8})$")


def adopt_untracked(held: dict, spreads: list[Spread], today: date) -> list[Spread]:
    """Option positions at Alpaca that the positions file does not know about (a crash before a save,
    a partial fill, an order placed by hand) become tracked single options again, so the hold limit, the
    stop and the risk limits all apply to them. Short legs cannot be closed safely on their own, so they
    are only reported."""
    known = {x for s in portfolio.active(spreads) for x in (s.long_symbol, s.short_symbol) if x}
    new = []
    for sym, (qty, avg) in held.items():
        if sym in known or not qty:
            continue
        m = OCC.match(sym)
        if qty < 0 or not m:
            log.event(f"untracked option position {sym} (qty {qty}) at Alpaca: not adopted, check it by hand", "warn")
            health.note(f"untracked position {sym} x{qty}")
            continue
        root, ymd, cp, k = m.groups()
        strike = int(k) / 1000
        s = Spread(root, "call" if cp == "C" else "put", sym, "", strike, strike,
                   f"20{ymd[:2]}-{ymd[2:4]}-{ymd[4:]}", int(qty), float(avg or 0), today.isoformat(),
                   status="open", structure="single", model_key="adopted")
        s.close_reason = ""
        new.append(s)
        log.event(f"picked up untracked option position {sym} x{qty} from Alpaca", "warn")
        health.note(f"picked up untracked {sym} x{qty}", fixed=True)   # now tracked and managed: no block
        log.append("trades", {**_row(s), "action": "adopted", "price": s.entry_debit,
                              "reason": "held at Alpaca but missing from the positions file"})
    spreads.extend(new)
    return new


def reconcile(broker, spreads: list[Spread], today: date) -> None:
    held = _held_positions(broker)
    for s in spreads:
        try:
            _reconcile_one(broker, s, held, today)
        except Exception as exc:   # one bad lookup must not stop the others
            log.event(f"could not check {s.symbol} ({s.id}): {exc!r}", "warn")
    adopt_untracked(held, spreads, today)


def _reconcile_one(broker, s: Spread, held: dict, today: date) -> None:
    if s.status == "pending" and s.order_id:
        st = broker.order_status(s.order_id)
        if st == "filled":
            s.status = "open"
            fill = broker.order_fill_price(s.order_id)
            if fill:
                s.entry_debit = fill
                fills.record_fill(s, "open_fill", fill)
            log.append("trades", {**_row(s), "action": "filled", "price": s.entry_debit, "status": st})
        elif st in DONE_FAILED:
            got = _filled_qty(broker, s.order_id)
            if got > 0:   # partly filled, the rest expired or was cancelled: keep what we got
                s.status, s.qty = "open", got
                fill = broker.order_fill_price(s.order_id)
                if fill:
                    s.entry_debit = fill
                    fills.record_fill(s, "open_fill", fill)
                log.append("trades", {**_row(s), "action": "partly filled", "price": s.entry_debit, "status": st})
            else:
                s.status = "cancelled"
                log.append("trades", {**_row(s), "action": "not filled", "status": st})
    elif s.status == "closing" and s.close_order_id:
        st = broker.order_status(s.close_order_id)
        if st == "filled":
            s.status, s.closed_on = "closed", today.isoformat()
            px = broker.order_fill_price(s.close_order_id)
            fills.record_fill(s, "close_fill", px)
            log.append("trades", {**_row(s), "action": "closed", "status": st,
                                  "price": px, "reason": s.close_reason})
        elif st in DONE_FAILED:
            got = _filled_qty(broker, s.close_order_id)
            if 0 < got < s.qty:   # partly closed: only the rest is still held
                s.qty -= got
                log.append("trades", {**_row(s), "action": "partly closed", "status": st,
                                      "price": broker.order_fill_price(s.close_order_id)})
            s.status = "open"  # try again next check
    elif s.status == "open" and s.long_symbol not in held:
        s.status, s.closed_on, s.close_reason = "closed", today.isoformat(), "legs no longer held"
        log.append("trades", {**_row(s), "action": "gone", "reason": s.close_reason})
    if s.status == "open" and s.long_symbol in held:
        q = abs(held[s.long_symbol][0])
        if 0 < q < s.qty:   # Alpaca holds fewer than we think (e.g. a partial close): close only what is held
            log.event(f"{s.long_symbol}: Alpaca holds {q}, file said {s.qty}; using {q}", "warn")
            health.note(f"{s.long_symbol} held {q}, expected {s.qty}", fixed=True)   # corrected just below
            s.qty = q


def live_strategy():
    """The strategy of the model that trades (its own `strategy` settings, within the contest ceilings)."""
    try:
        return for_model(model_cls(model_key()))
    except Exception as exc:  # never let a broken model file stop exits
        log.event(f"could not load the live model's strategy ({exc!r}); using defaults", "warn")
        return STRATEGY


def manage_exits(broker, spreads: list[Spread], today: date, dry_run: bool, params=None) -> None:
    params = params or live_strategy()
    for s in list(spreads):
        if s.status != "open":
            continue
        try:
            _exit_one(broker, s, today, dry_run, params)
        except Exception as exc:   # one failed close must not stop the other exits
            log.event(f"could not close {s.symbol} ({s.id}): {exc!r}", "error")
        persist(spreads)


def _exit_one(broker, s: Spread, today: date, dry_run: bool, params) -> None:
    reason = must_close(s.days_to_expiry(today), s.trading_days_held(today), s.hold_days or params.hold_days, RISK)
    credit_stop = s.credit_stop_multiple if s.structure == "credit" else None
    v = None
    if not reason and (s.profit_take_pct or s.stop_loss_pct or credit_stop) and hasattr(broker, "spread_value"):
        try:
            v = broker.spread_value(s.long_symbol, s.short_symbol, s.structure)
        except Exception as exc:
            v = None
            log.event(f"no quote for {s.symbol} spread: {exc!r}", "warn")
        if v is not None:
            reason = exit_reason(s.structure, s.entry_debit, v, s.width, s.profit_take_pct, s.stop_loss_pct,
                                 credit_stop)
    if not reason:
        return
    if dry_run:
        log.event(f"[dry-run] would close {s.symbol} {s.kind} spread: {reason}")
        return
    # a fresh id on every attempt: Alpaca refuses a repeated client order id, so a retry after a
    # cancelled or rejected close the same day would otherwise fail every hour
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    if v is None and hasattr(broker, "spread_value"):   # the quote at close time, for the fills check only
        try:
            v = broker.spread_value(s.long_symbol, s.short_symbol, s.structure)
        except Exception:
            v = None
    s.close_order_id = broker.close_spread(s.long_symbol, s.short_symbol, s.qty, f"close-{s.id}-{stamp}")
    s.status, s.close_reason = "closing", reason
    fills.record_fill(s, "close", None, quote_mid=v)
    log.append("trades", {**_row(s), "action": "close", "order_id": s.close_order_id,
                          "status": "submitted", "reason": reason})


def forecasts(source: str):
    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    prices = load_prices(universe, years=LIVE_TRAIN_YEARS, source=source)
    if source != "synthetic":
        prices = completed_bars(prices)   # forecast from yesterday's full close, as in the backtest
    if source != "synthetic":
        from .events import prefetch_earnings
        prefetch_earnings(list(prices))
    key = model_key()
    cls = model_cls(key)
    params = for_model(cls)
    if NO_BRAKES:
        params = no_brakes(params)
    data = build_dataset(prices, params.horizon_days)
    last_date = data["date"].max()
    if RUNNER_UP and RUNNER_UP.get("file"):
        model = cls().fit(data, as_of=last_date)
    else:
        model = load_or_train(key, data, as_of=last_date, store_dir=portfolio.PATH.parent)
    log.event(f"model: {model.name}/{model.version}")
    latest = data[data["symbol"].isin(WATCHLIST)].sort_values("date").groupby("symbol").tail(1)
    stale = latest[(last_date - latest["date"]).dt.days > 5]
    global FRESHNESS
    FRESHNESS = {"last_bar": last_date, "stale": int(len(stale)), "total": int(len(latest))}
    if len(stale):
        log.event(f"stale data for {list(stale['symbol'])}, skipping them", "warn")
        latest = latest.drop(stale.index)
    fcs = model.forecast(latest)
    for fc in fcs:
        log.append("forecasts", {"date": fc.date.date(), "symbol": fc.symbol, "p_up": round(fc.p_up, 4),
                                 "direction": fc.direction, "confidence": round(fc.confidence, 4),
                                 "model": f"{model.name}/{model.version}", "model_key": key})
    note_stand_aside(model, latest, fcs, key)
    closes = {s: float(prices[s]["close"].iloc[-1]) for s in WATCHLIST if s in prices}
    PRICES.clear()
    PRICES.update({s: prices[s] for s in WATCHLIST if s in prices})
    return fcs, closes, params, key


def no_brakes(params):
    """The champion's settings at 5% per trade with the drawdown brake off (the "no brakes" account only)."""
    from dataclasses import replace
    return replace(params, risk_per_trade_pct=NO_BRAKES_RISK, dd_brake_pct=None)


def note_stand_aside(model, latest, fcs, key) -> None:
    """v11 sits out new calls while Google 'stock market crash' searches are CRASH_X times usual. Record that
    decision in the run log (events, skips and logs/stand_aside.csv), with what the plain v9 forecast would have
    been, so a quiet day reads as a choice and not a fault. On those days the nightly shadow step also
    practice-trades "v10 at 5% per trade, no brakes" (agent/shadow.py, no orders). Never stops the run."""
    STOOD_ASIDE.clear()
    col, x = getattr(model, "CRASH_COL", None), getattr(model, "CRASH_X", None)
    if not col or x is None or col not in latest:
        return
    try:
        crash = {s: float(v) for s, v in zip(latest["symbol"], latest[col].astype(float))}
        reading = max((v for v in crash.values() if v == v), default=float("nan"))
        if not reading >= x:
            shown = "no reading" if reading != reading else f"{reading:.2f}x usual"
            log.event(f"crash searches: {shown} (v11 sits out calls at {x:g}x): trading as normal")
            return
        raw = {f.symbol: f.p_up for f in model.forecast(latest.drop(columns=[col]))}
        held = [fc.symbol for fc in fcs if abs(fc.p_up - 0.5) < 1e-9 and raw.get(fc.symbol, 0.5) > 0.5
                and crash.get(fc.symbol, 0.0) >= x]
        for sym in held:
            STOOD_ASIDE[sym] = (f"v11 stood aside on purpose: Google 'stock market crash' searches are {reading:.1f}x "
                                f"usual (it sits out new calls at {x:g}x). Without this rule the forecast was a "
                                f"{raw[sym]:.0%} chance of a rise")
        log.append("stand_aside", {"date": max(fc.date for fc in fcs).date() if fcs else None, "model_key": key,
                                   "rule": "crash_search", "reading": round(reading, 3), "threshold": x,
                                   "symbols": " ".join(held),
                                   "would_have_p_up": " ".join(f"{s}:{raw[s]:.3f}" for s in held)})
        log.event(f"v11 is standing aside from new calls today: Google 'stock market crash' searches are "
                  f"{reading:.1f}x usual (limit {x:g}x). Calls it would otherwise have weighed: "
                  f"{', '.join(held) or 'none'}. Tonight's shadow step practice-trades v10 at 5% (no orders).")
    except Exception as exc:   # a note must never stop trading
        log.event(f"could not record the stand-aside note: {exc!r}", "warn")


def _equity_history() -> list[float]:
    """This account's equity from its balances log, oldest first (for the drawdown brake)."""
    import csv

    out = []
    try:
        with (log.DIR / "balances.csv").open() as fh:
            for r in csv.DictReader(fh):
                try:
                    out.append(float(r.get("equity") or 0))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def open_new(broker, spreads, acct, source: str, dry_run: bool, today: date) -> None:
    """Find and open today's new trades. Account 1 also writes them to today's plan, for account 2."""
    global PLAN_ENTRIES
    record = not (JUDGE or DEBATE or NO_BRAKES)   # only account 1 writes the plan account 2 copies
    PLAN_ENTRIES = [] if record else None
    complete = False
    try:
        _open_new(broker, spreads, acct, source, dry_run, today)
        complete = True
    finally:
        if record:
            try:
                from . import plan
                plan.write(today, PLAN_ENTRIES or [], complete, dry_run)
            except Exception as exc:
                log.event(f"could not write today's trade plan: {exc!r}", "error")
            PLAN_ENTRIES = None


def _open_new(broker, spreads, acct, source: str, dry_run: bool, today: date) -> None:
    if daily_loss_hit(acct.equity, acct.last_equity, RISK, RISK_CEILING):
        log.event("daily loss stop hit: no new trades today", "warn")
        skip(None, "the account lost the contest's daily maximum today, so no new trades", "account")
        return
    h = health.before_forecasts(acct, spreads, today)
    if h.blocked:
        health.record(h, "trade")
        skip(None, "kill switch: " + " | ".join(h.reasons), "health")
        return
    global FRESHNESS
    FRESHNESS = None
    fcs, closes, params, key = forecasts(source)
    if FRESHNESS is not None:
        health.check_data(h, FRESHNESS["last_bar"], today, FRESHNESS["stale"], FRESHNESS["total"])
    health.check_forecasts(h, fcs)
    health.record(h, "trade")
    if h.blocked:
        for fc in fcs:
            skip(fc, "kill switch: " + " | ".join(h.reasons), "health")
        return
    bad = [fc for fc in fcs if not health.usable(fc)]
    if bad:   # one stock's broken forecast skips only that stock
        log.event(f"unusable forecast for {', '.join(fc.symbol for fc in bad)}: skipping only those", "warn")
        for fc in bad:
            skip(fc, "the model gave no usable forecast for this stock", "health")
        fcs = [fc for fc in fcs if health.usable(fc)]
    if daily_loss_hit(acct.equity, acct.last_equity, RISK, params):
        log.event("strategy's daily loss stop hit: no new trades today", "warn")
        for fc in fcs:
            skip(fc, f"the account is down {params.daily_loss_stop_pct:.0%} today (the strategy's daily stop)", "account")
        return
    state = {"opened": 0}
    for fc in sorted(fcs, key=lambda f: -f.confidence):
        try:
            _open_one(broker, spreads, acct, fc, closes, params, key, dry_run, today, state)
        except Exception as exc:   # one symbol's failure (chain, quote, order) skips only that symbol
            log.event(f"{fc.symbol}: skipped after an error: {exc!r}", "error")
            skip(fc, f"error: {exc!r}"[:300], "error")
        persist(spreads)


def _open_one(broker, spreads, acct, fc, closes, params, key, dry_run, today, state) -> None:
    opened = state["opened"]
    spot = broker.latest_price(fc.symbol) if broker else closes[fc.symbol]
    idea = decide(fc, spot, params)
    if idea is None:
        if fc.symbol in STOOD_ASIDE:
            skip(fc, STOOD_ASIDE[fc.symbol], "stand_aside")
        else:
            skip(fc, why_no_idea(fc, params), "signal")
        return
    if opened >= params.max_new_trades_per_day:
        skip(fc, f"already opened the most new trades allowed in a day ({params.max_new_trades_per_day})", "limit")
        return
    act = portfolio.active(spreads)
    holding = any(s.symbol == fc.symbol for s in act)
    if broker is None:
        log.event(f"[dry-run, no broker] idea: {idea.structure} {idea.kind} spread on {idea.symbol} "
                  f"(p_up={fc.p_up:.3f}, buy ~{idea.long_strike_target:.2f}, sell ~{idea.short_strike_target:.2f})")
        return
    q = broker.find_spread(idea, spot, params)
    if q is None:
        log.event(f"no usable option chain for {fc.symbol}", "warn")
        skip(fc, "no suitable options found (strikes or expiry dates not available, or no prices)", "options")
        return
    gapwatch.record(q, fc.symbol, today, model_key=key)   # watch-only: logs the buy-sell gap, never changes the trade
    width = abs(q.short_strike - q.long_strike)
    limit = q.limit_price()
    logged = {"done": False}

    def note_quote(traded: bool = False, spread=None, qty=None) -> None:
        """Real quote vs the backtest's assumed price, for every option looked up (agent/fills.py)."""
        if not logged["done"]:
            logged["done"] = True
            fills.record_quote(q, spot, PRICES.get(fc.symbol), fc.symbol, idea.kind, today, traded=traded,
                               limit=limit, spread_id=spread.id if spread else "", qty=qty, model_key=key)
    if idea.structure == "single":
        bad = limit <= 0 or limit > params.max_premium_pct * spot
    elif idea.structure == "debit":
        bad = limit <= 0 or limit > params.max_debit_to_width * width
    else:
        bad = limit <= 0 or limit < params.min_credit_to_width * width or limit >= width
    if bad:
        log.event(f"skip {fc.symbol}: {idea.structure} {limit} vs width {width}")
        what = {"single": f"the option cost {limit:.2f}, more than {params.max_premium_pct:.0%} of the share price",
                "debit": f"the spread cost {limit:.2f}, too much for its {width:g} width",
                "credit": f"the spread paid only {limit:.2f} for its {width:g} width"}[idea.structure]
        skip(fc, f"price not worth it: {what}", "price")
        note_quote()
        return
    risk_pct = risk_fraction(fc.p_up, params, *peak_and_bounce(_equity_history(), acct.equity))
    if DEBATE:   # account 3 (account 2 never gets here: it copies the plan, see open_from_plan)
        if holding or len(act) >= min(params.max_open_positions, RISK.max_open_positions):
            skip(fc, "risk limits: already holding this symbol or the maximum number of positions", "risk")
            return   # no point paying for an AI check on a trade the limits would block
        pre = check_trade(acct.equity, acct.last_equity, len(act), max_loss_per_share(idea.structure, limit, width),
                          holding, params=params, risk_pct=risk_pct * AI_MAX_MULT,
                          open_risk=sum(s.max_loss for s in act))
        if not pre.allowed:   # too small (or too much risk) even at the largest size the AI could give
            skip(fc, f"risk limits: {pre.reason}", "risk")
            return
        from .debate import review
        mult, why = review(fc, idea, q, spot, PRICES, broker, params)
        if mult <= 0:
            skip(fc, f"AI debate: {why}"[:400], "judge")
            note_quote()
            return
        risk_pct *= mult
    gate = check_trade(acct.equity, acct.last_equity, len(act), max_loss_per_share(idea.structure, limit, width),
                       holding, params=params, risk_pct=risk_pct,
                       open_risk=sum(s.max_loss for s in act))
    if not gate.allowed:
        log.append("trades", {"action": "blocked", "symbol": fc.symbol, "kind": idea.kind,
                              "structure": idea.structure, "price": limit, "reason": gate.reason})
        skip(fc, f"risk limits: {gate.reason}", "risk")
        note_quote()
        return
    s = Spread(fc.symbol, idea.kind, q.long_symbol, q.short_symbol, q.long_strike, q.short_strike,
               q.expiry.isoformat(), gate.qty, limit, today.isoformat(), structure=idea.structure,
               hold_days=params.hold_days, profit_take_pct=params.profit_take_pct,
               stop_loss_pct=params.stop_loss_pct, model_key=key,
               credit_stop_multiple=params.credit_stop_multiple if idea.structure == "credit" else None)
    entry = None
    if PLAN_ENTRIES is not None:
        entry = _plan_entry(s, fc, idea, spot, limit, width, risk_pct, params)
        PLAN_ENTRIES.append(entry)
    if dry_run:
        log.event(f"[dry-run] would open {gate.qty}x {s.symbol} {s.structure} {s.kind} spread "
                  f"buy {s.long_strike} / sell {s.short_strike} exp {s.expiry} @ {limit}")
        note_quote()
        return
    s.order_id = broker.open_spread(q, gate.qty, limit, f"open-{s.id}")
    if entry is not None:
        entry.update(placed=True, order_id=s.order_id)
    spreads.append(s)
    persist(spreads)
    note_quote(traded=True, spread=s, qty=gate.qty)
    state["opened"] = opened + 1
    log.append("trades", {**_row(s), "action": "open", "price": limit, "status": "submitted",
                          "reason": f"p_up={fc.p_up:.3f}"})


def _plan_entry(s: Spread, fc, idea, spot, limit, width, risk_pct, params) -> dict:
    """One planned trade, with everything account 2 needs to copy it exactly."""
    try:
        from .judge import price_summary
        recent = price_summary(PRICES.get(fc.symbol))
    except Exception:
        recent = {}
    return {"symbol": s.symbol, "p_up": round(float(fc.p_up), 6), "bullish": bool(idea.bullish), "kind": s.kind,
            "structure": s.structure, "long_symbol": s.long_symbol, "short_symbol": s.short_symbol,
            "long_strike": s.long_strike, "short_strike": s.short_strike, "expiry": s.expiry, "limit": limit,
            "width": width, "max_loss_per_share": max_loss_per_share(s.structure, limit, width),
            "risk_pct": round(float(risk_pct), 6), "qty": s.qty, "spot": round(float(spot), 4),
            "hold_days": s.hold_days, "horizon_days": getattr(params, "horizon_days", None),
            "profit_take_pct": s.profit_take_pct, "stop_loss_pct": s.stop_loss_pct,
            "credit_stop_multiple": s.credit_stop_multiple, "model_key": s.model_key,
            "account1_spread_id": s.id, "order_id": "", "placed": False, "recent_prices": recent}


def open_from_plan(broker, spreads, acct, dry_run: bool, today: date) -> None:
    """Account 2: copy account 1's planned trades, each resized by the AI Judge panel. Nothing else."""
    from . import ledger
    from . import plan as planmod

    try:
        p = planmod.load(today)
    except planmod.PlanError as exc:
        log.event(f"account 2: {exc}; no new trades today", "error")
        skip(None, f"trade plan refused: {exc}"[:300], "plan")
        return
    if p is None:
        log.event("account 2: no trade plan from account 1 today, so no new trades", "warn")
        skip(None, "no trade plan from account 1 today (account 2 only copies account 1's trades)", "plan")
        return
    mine = planmod.code_version()
    if p.get("code_version") != mine:
        log.event(f"account 2: the plan was made by code {p.get('code_version')}, this is {mine}; no new trades", "error")
        skip(None, "the trade plan was made by a different code version", "plan")
        return
    entries = [e for e in p.get("entries", []) if e.get("placed") or dry_run]
    log.event(f"account 2: copying {len(entries)} planned trade(s) from plan {p['fingerprint'][:12]}")
    if not entries:
        return
    h = health.before_forecasts(acct, spreads, today)   # account 2's own kill switch (pause, failures, mismatch)
    health.record(h, "trade")
    if h.blocked:
        skip(None, "kill switch: " + " | ".join(h.reasons), "health")
        return
    if daily_loss_hit(acct.equity, acct.last_equity, RISK, RISK_CEILING):
        for e in entries:
            ledger.append("skip", {"date": today.isoformat(), "plan_fingerprint": p["fingerprint"], "plan_entry": e,
                                   "reason": "contest daily loss stop on account 2"})
        skip(None, "the account lost the contest's daily maximum today, so no new trades", "account")
        return
    try:
        from .judge_score import briefing_extras
        extras = briefing_extras()
    except Exception as exc:
        log.event(f"no track record for the judge: {exc!r}", "warn")
        extras = {}
    for e in entries:
        try:
            _copy_one(broker, spreads, acct, e, p, dry_run, today, extras)
        except Exception as exc:
            log.event(f"{e.get('symbol')}: account 2 copy failed: {exc!r}", "error")
            skip(None, f"error: {exc!r}"[:300], "error")
        persist(spreads)


def _copy_one(broker, spreads, acct, e: dict, p: dict, dry_run: bool, today: date, extras: dict) -> None:
    from types import SimpleNamespace

    import pandas as pd

    from . import judge, ledger
    from .broker import SpreadQuote
    from .model import Forecast
    from .plan import sized_qty

    fc = Forecast(e["symbol"], pd.Timestamp(today), float(e["p_up"]))
    idea = SimpleNamespace(symbol=e["symbol"], kind=e["kind"], structure=e["structure"], bullish=e["bullish"])
    q = SpreadQuote(e["long_symbol"], e["short_symbol"], e["long_strike"], e["short_strike"],
                    date.fromisoformat(e["expiry"]), mid=e["limit"], natural=e["limit"], structure=e["structure"])
    params = SimpleNamespace(horizon_days=e.get("horizon_days"), hold_days=e.get("hold_days"))
    base = {"date": today.isoformat(), "plan_fingerprint": p["fingerprint"], "code_version": p.get("code_version"),
            "plan_entry": e, "dry_run": dry_run}
    act = portfolio.active(spreads)
    holding = any(x.symbol == e["symbol"] for x in act)
    open_risk = sum(x.max_loss for x in act)

    def gate():   # contest ceilings only: account 1's strategy settings and brakes are already in the plan
        return check_trade(acct.equity, acct.last_equity, len(act), e["max_loss_per_share"], holding,
                           params=RISK_CEILING, risk_pct=RISK.max_risk_per_trade_pct, open_risk=open_risk)

    pre = gate()
    if not pre.allowed:   # no point paying for the AI on a trade the contest limits block anyway
        ledger.append("skip", {**base, "reason": f"contest limit: {pre.reason}"})
        skip(fc, f"risk limits: {pre.reason}", "risk")
        return
    size, why, jrec = judge.review(fc, idea, q, e["spot"], None, broker, params,
                                   extras={**extras, "recent_prices": e.get("recent_prices")},
                                   seed=p["fingerprint"] + e["symbol"])
    target = sized_qty(int(e["qty"]), size)
    rec = {**base, "judge": jrec, "size": size, "reason": why, "qty_plan": int(e["qty"]), "qty_asked": target,
           "qty_used": 0, "limited_by": None, "order_id": None, "account2_spread_id": None}
    if target == 0:
        ledger.append("decision", rec)
        skip(fc, f"AI judge: {why}"[:400], "judge")
        return
    g = gate()
    qty = min(target, g.qty)
    rec.update(qty_used=qty, limited_by=None if qty == target else f"contest limit: {g.reason if not g.allowed else 'risk per trade'}")
    if qty < 1:
        rec["qty_used"] = 0
        ledger.append("decision", rec)
        skip(fc, f"risk limits: {g.reason}", "risk")
        return
    s = Spread(e["symbol"], e["kind"], e["long_symbol"], e["short_symbol"], e["long_strike"], e["short_strike"],
               e["expiry"], qty, e["limit"], today.isoformat(), structure=e["structure"],
               hold_days=e.get("hold_days") or 0, profit_take_pct=e.get("profit_take_pct"),
               stop_loss_pct=e.get("stop_loss_pct"), model_key=e.get("model_key") or "",
               credit_stop_multiple=e.get("credit_stop_multiple"))
    rec["account2_spread_id"] = s.id
    if dry_run:
        log.event(f"[dry-run] account 2 would open {qty}x {s.symbol} ({e['qty']} planned, judge size {size:g}): {why}")
        ledger.append("decision", rec)
        return
    try:
        s.order_id = broker.open_spread(q, qty, e["limit"], f"open-{s.id}")
        rec["order_id"] = s.order_id
    except Exception as exc:
        rec["order_error"] = repr(exc)[:300]
        ledger.append("decision", rec)
        raise
    spreads.append(s)
    persist(spreads)
    ledger.append("decision", rec)
    log.append("trades", {**_row(s), "action": "open", "price": e["limit"], "status": "submitted",
                          "reason": f"plan {p['fingerprint'][:8]}, judge size {size:g}: {why}"[:300]})


def probe_chains(broker, params=None) -> list[dict]:
    """Weekend test (dry run with --force): look up a real option and its quote for every watchlist symbol,
    both directions, exactly as an entry would, without placing anything. Proves the chain, quote and
    pricing calls work before the first live day, even when no forecast is strong enough to trade."""
    from .model import Forecast
    import pandas as pd

    params = params or live_strategy()
    out = []
    for sym in WATCHLIST:
        for p_up in (0.99, 0.01):
            row = {"symbol": sym, "side": "up" if p_up > 0.5 else "down"}
            try:
                spot = broker.latest_price(sym)
                idea = decide(Forecast(sym, pd.Timestamp.today(), p_up), spot, params)
                if idea is None:
                    continue
                q = broker.find_spread(idea, spot, params)
                row.update(spot=round(spot, 2), result="no usable option" if q is None else "ok")
                if q is not None:
                    row.update(option=q.long_symbol + (f" / {q.short_symbol}" if q.short_symbol else ""),
                               mid=round(q.mid, 2), limit=q.limit_price(), expiry=str(q.expiry))
                    try:
                        row["value_check"] = broker.spread_value(q.long_symbol, q.short_symbol, q.structure)
                    except Exception as exc:
                        row["value_check"] = f"error {exc!r}"
            except Exception as exc:
                row.update(result=f"error {exc!r}"[:200])
            out.append(row)
            log.event(f"[probe] {row}")
    return out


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
    ap.add_argument("--account", type=int, choices=[1, 2, 3], default=1,
                    help="1 = champion (ALPACA_API_KEY); 2 = champion + AI judge (ALPACA_API_KEY_2, logs/account2, "
                         "state/account2); 3 = champion at 5%% per trade, no brakes (ALPACA_API_KEY_3, logs/account3, state/account3)")
    args = ap.parse_args(argv)
    today = date.today()
    global JUDGE, DEBATE, NO_BRAKES, SAVE_AS_WE_GO
    spreads = None
    health.reset()

    try:
        suffix = "" if args.account == 1 else f"_{args.account}"
        key_id, secret = os.getenv("ALPACA_API_KEY" + suffix), os.getenv("ALPACA_SECRET_KEY" + suffix)
        has_keys = bool(key_id and secret)
        if args.account == 2:
            log.DIR = LOG_DIR / "account2"
            portfolio.PATH = STATE_DIR / "account2" / "positions.json"
            if not has_keys and not args.dry_run:
                print("second paper account not set up (ALPACA_API_KEY_2 / ALPACA_SECRET_KEY_2): skipped")
                return 0
            JUDGE = True
            log.event("account 2: account 1's planned trades, each resized by the AI judge panel")
        if args.account == 3:
            log.DIR = LOG_DIR / "account3"
            portfolio.PATH = STATE_DIR / "account3" / "positions.json"
            if not has_keys and not args.dry_run:
                print("third paper account not set up (ALPACA_API_KEY_3 / ALPACA_SECRET_KEY_3): skipped")
                return 0
        if args.account == NO_BRAKES_ACCOUNT:
            NO_BRAKES = True
            from . import config
            config.GUARD = config.GuardLimits(stop_pct=1.0)   # this process only: no -4% close-all for this account
            log.event(f"account {args.account}: the champion at {NO_BRAKES_RISK:.0%} per trade, no brakes "
                      "(no -4% close-all, no drawdown brake)")
        if not has_keys and not args.dry_run:
            log.event("ALPACA_API_KEY / ALPACA_SECRET_KEY not set", "error")
            return 1
        broker = None
        if has_keys:
            from .broker import AlpacaBroker
            broker = AlpacaBroker(key_id, secret)
            if not args.force and not broker.market_open():
                log.event("market closed, nothing to do")
                return 0

        SAVE_AS_WE_GO = not args.dry_run
        spreads = portfolio.load()
        if broker:
            reconcile(broker, spreads, today)
            name = health._account_name()
            if guard.apply_closes(spreads, name, today):   # close orders sent by the 15-minute loss check
                reconcile(broker, spreads, today)
            persist(spreads)
            acct = broker.account()
            if guard.triggered(acct):   # down 4% on the day: close everything, biggest losers first (guard.py)
                ch = guard.day_change(acct)
                log.event(f"DAILY LOSS GUARD: down {-ch:.1%} today; closing every open position, no new trades", "error")
                guard.flatten(broker, spreads, today, args.dry_run, f"down {-ch:.1%} today")
                if not args.dry_run:
                    guard.mark_stopped(today)
                persist(spreads)
            manage_exits(broker, spreads, today, args.dry_run)
        else:
            from .broker import Account
            acct = Account(100_000.0, 100_000.0, 100_000.0, 100_000.0)

        day_pnl = (acct.equity / acct.last_equity - 1) if acct.last_equity else 0.0
        log.append("balances", {"equity": acct.equity, "cash": acct.cash, "last_equity": acct.last_equity,
                                "day_pnl_pct": round(day_pnl * 100, 3),
                                "open_positions": len(portfolio.active(spreads))})
        if broker and args.account == 1:
            try:  # the S&P 500 (SPY) alongside the account, for the dashboard
                log.append("benchmark", {"spy": round(float(broker.latest_price("SPY")), 2)})
            except Exception as exc:
                log.event(f"no SPY price: {exc!r}", "warn")
        marker = portfolio.PATH.with_name("last_trade_run.txt")
        if args.mode == "trade":
            already = marker.exists() and marker.read_text().strip() == today.isoformat()
            if already and not args.force:
                log.event("entries already ran today; only exits were checked")
            else:
                if JUDGE:   # account 2 copies account 1's plan; the AI Judge only resizes
                    open_from_plan(broker, spreads, acct, args.dry_run, today)
                else:
                    open_new(broker, spreads, acct, args.source, args.dry_run, today)
                if not args.dry_run:
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.write_text(today.isoformat())
        if not args.dry_run:
            portfolio.save(spreads)
        if broker and args.dry_run and args.force and args.mode == "trade":
            probe_chains(broker)
        log.event(f"run finished ({args.mode}{', dry-run' if args.dry_run else ''})")
        return 0
    except Exception as exc:
        log.event(f"run failed: {exc!r}", "error")
        traceback.print_exc()
        if spreads is not None:
            persist(spreads)   # keep whatever was opened or closed before the failure
        return 1
    finally:
        SAVE_AS_WE_GO = False


if __name__ == "__main__":
    sys.exit(main())
