"""Walk-forward backtest over the past N years.

How it avoids look-ahead:
  - the model is refit every `retrain_every` days using only rows whose label
    (the close `horizon` days later) was already known on the refit date;
  - a forecast made from day d's close is traded at day d+1's open;
  - option prices are estimated with Black-Scholes from trailing realised vol.

Models learn from the wider TRAIN_UNIVERSE but only WATCHLIST symbols are traded.

Run:  python -m agent.backtest [--models logreg,lightgbm,tft] [--source auto|alpaca|yfinance|synthetic]
                               [--save-champion]
The replay is split into IMPROVE.wf_windows consecutive walk-forward windows (the last is the
holdout). With several models, each is backtested on the same data and the one with the best mean
window score (score = return - 0.5 x |max drawdown|, ties -> lower drawdown) is champion.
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
from .pricing import bs_price, vertical_price
from .risk import check_trade, must_close
from .strategy import decide, exit_reason, peak_and_bounce, for_model, max_loss_per_share, risk_fraction, round_strikes


@dataclass
class SimTrade:
    symbol: str
    kind: str            # option type
    long_k: float        # bought strike
    short_k: float       # sold strike
    expiry: pd.Timestamp
    qty: int
    entry_date: pd.Timestamp
    entry_idx: int
    entry_price: float   # debit paid or credit received, per share, after slippage
    p_up: float
    structure: str = "debit"
    params: object = None             # strategy that opened it (style switching); None = the run's strategy
    style: str = ""
    exit_idx: int | None = None
    exit_date: pd.Timestamp | None = None
    exit_price: float | None = None   # value received (debit) or paid (credit) on exit, per share
    reason: str = ""
    occ: str = ""                     # real listed contract (only when priced from real option bars)
    real_ratio: float = 1.0           # real entry price / model price, used on days with no real bar

    @property
    def sign(self) -> int:
        return -1 if self.structure == "credit" else 1

    @property
    def width(self) -> float:
        return abs(self.short_k - self.long_k)

    @property
    def max_loss(self) -> float:
        return max_loss_per_share(self.structure, self.entry_price, self.width) * 100 * self.qty

    @property
    def pnl(self) -> float:
        return self.sign * ((self.exit_price or 0.0) - self.entry_price) * 100 * self.qty


def _iv(vol20: float, bt: BacktestParams) -> float:
    if not np.isfinite(vol20):
        vol20 = 0.25
    return max(vol20 * bt.iv_multiplier, bt.iv_floor)


def _vertical(spot, buy_k, sell_k, structure, t_years, rate, vol, kind) -> float:
    """Value per share of the vertical that a debit spread owns / a credit spread owes (>= 0),
    or of the one option a single-option trade owns."""
    if structure == "single":
        return bs_price(spot, buy_k, t_years, rate, vol, kind)
    a, b = (buy_k, sell_k) if structure == "debit" else (sell_k, buy_k)
    return min(vertical_price(spot, a, b, t_years, rate, vol, kind), abs(sell_k - buy_k))


def _value(t: SimTrade, spot: float, date: pd.Timestamp, vol: float, bt: BacktestParams,
           book=None, field: str = "vw") -> float:
    days = max((t.expiry - date).days, 0)
    model = _vertical(spot, t.long_k, t.short_k, t.structure, days / 365.0, bt.risk_free_rate, vol, t.kind)
    if book is not None and t.occ:   # real option bars (agent.real_options): the real price when there is one
        return book.value(t, date, field, model, spot, vol)
    return model


def _price_trade(fc, spot: float, sp, day, i: int, vol: float, bt: BacktestParams, book=None) -> SimTrade | None:
    """The trade `sp` would open on this forecast at today's open (qty 1), or None if it would not trade.
    book: optional agent.real_options.OptionBook: price single options from real listed contracts.
    A book that has its own price_trade() (research, agent/structure_study.py) builds the whole trade itself."""
    if book is not None and hasattr(book, "price_trade"):
        return book.price_trade(fc, spot, sp, day, i, vol, bt)
    idea = decide(fc, spot, sp)
    if idea is None:
        return None
    long_k, short_k = round_strikes(idea, spot)
    expiry = day + pd.Timedelta(days=sp.target_dte)
    real = book.entry(fc.symbol, idea, spot, day, sp) if (book is not None and idea.structure == "single") else None
    if real is not None:
        long_k = short_k = real["strike"]
        expiry = real["expiry"]
    width = abs(short_k - long_k)
    mid = _vertical(spot, long_k, short_k, idea.structure, max((expiry - day).days, 0) / 365.0,
                    bt.risk_free_rate, vol, idea.kind)
    model_mid = mid
    if real is not None:
        mid = real["price"]
    if idea.structure == "single":
        price = mid * (1 + bt.slippage_pct)
        if price <= 0.01 or price > sp.max_premium_pct * spot:
            return None
    elif idea.structure == "debit":
        price = mid * (1 + bt.slippage_pct)
        if price > sp.max_debit_to_width * width:
            return None
    else:
        price = mid * (1 - bt.slippage_pct)
        if price < sp.min_credit_to_width * width:
            return None
    t = SimTrade(fc.symbol, idea.kind, long_k, short_k, expiry, 1, day, i, price, fc.p_up, idea.structure)
    if real is not None:
        t.occ = real["occ"]
        t.real_ratio = mid / model_mid if model_mid > 0 else 1.0
    return t


def _close(t: SimTrade, value: float, day, reason: str, bt: BacktestParams) -> float:
    """Close at `value`; returns the cash change."""
    slip = bt.slippage_pct * t.sign
    t.exit_price = value * (1 - slip)
    t.exit_date, t.reason = day, reason
    return t.sign * t.exit_price * 100 * t.qty


def window_bounds(index: pd.DatetimeIndex, k: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """k consecutive, equal walk-forward windows covering the replay (the last one is the holdout)."""
    n = len(index)
    cuts = [round(n * j / k) for j in range(k + 1)]
    return [(index[cuts[j]], index[cuts[j + 1] - 1]) for j in range(k) if cuts[j + 1] > cuts[j]]


def _slice_metrics(curve: pd.Series, fc: pd.DataFrame, tr: pd.DataFrame, start, end) -> dict:
    before = curve[curve.index < start]
    eq = curve[(curve.index >= start) & (curve.index <= end)]
    if len(before):  # measure from the previous close so the first day's move counts
        eq = pd.concat([before.iloc[-1:], eq])
    f = fc[(fc["date"] >= start) & (fc["date"] <= end)] if len(fc) else fc
    ed = pd.to_datetime(tr["entry_date"]) if len(tr) else None
    t = tr[(ed >= start) & (ed <= end)] if len(tr) else tr
    return scoring.metrics(eq, f, t)


def run_backtest(
    prices: dict[str, pd.DataFrame],
    model_factory=ForecastModel,
    strategy: StrategyParams | None = None,
    risk: RiskLimits = RISK,
    bt: BacktestParams = BACKTEST,
    train_prices: dict[str, pd.DataFrame] | None = None,
    windows: int | None = None,
    switch=None,
    overlay=None,
    skim: float | None = None,
    book=None,
) -> dict:
    """prices: the symbols to trade. train_prices: extra symbols the model may learn from.
    strategy: defaults to the model's own (`strategy` class attribute, see strategy.resolve).
    switch: optional agent.styles.StyleSwitch: picks a trading style per signal (research).
    overlay: optional agent.overlays.Overlay: skips/flips signals or adds extra trades (research).
    skim: optional share (0..1) of each month's profit moved at month end from the trading account into
        SPY bought and held (research, "core and satellite"). Bets are then sized on the trading account
        only; the reported equity is the trading account plus the SPY pot.
    book: optional agent.real_options.OptionBook: single options are priced from real historical option
        bars where they exist (Jan 2024 on), and from the model elsewhere. When None and
        bt.option_prices == "real" (the default since 2026-11-29, Kirsten: "we want to beat the real market"),
        the shared book from the committed cache in data/real_options/ is used."""
    from .config import IMPROVE

    if book is None and getattr(bt, "option_prices", "model") == "real":
        from .real_options import shared_book
        book = shared_book(bt)
    stats0 = dict(book.stats) if book is not None else {}
    strategy = strategy or for_model(model_factory)
    if switch is not None:
        switch.setup(strategy)
    shadows: list[SimTrade] = []
    agent_curve: list[float] = []        # the trading account alone (differs from `curve` only when skimming)
    pot_shares, skimmed, month_start = 0.0, 0.0, bt.starting_equity
    windows = windows or IMPROVE.wf_windows
    prices = {s: df for s, df in prices.items()}
    learn = {**(train_prices or {}), **prices}
    data = build_dataset(learn, strategy.horizon_days)
    if overlay is not None:
        overlay.setup(strategy, data)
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
    fc_index: dict = {}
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

        def exits(trades):
            keep, done, cash_in = [], [], 0.0
            for t in trades:
                if t.symbol not in bars:
                    keep.append(t)
                    continue
                sp = t.params or strategy
                dte = (t.expiry - day).days
                v = _value(t, float(bars[t.symbol]["open"]), day, vol_for(t.symbol), bt, book, "vw")
                reason = (must_close(dte, i - t.entry_idx, sp.hold_days, risk)
                          or exit_reason(t.structure, t.entry_price, v, t.width,
                                         sp.profit_take_pct, sp.stop_loss_pct, sp.credit_stop_multiple))
                if not reason and overlay is not None and hasattr(overlay, "should_exit") and overlay.should_exit(t, i, day):
                    reason = "overlay exit"
                if reason:
                    cash_in += _close(t, v, day, reason, bt)
                    t.exit_idx = i
                    done.append(t)
                else:
                    keep.append(t)
            return keep, done, cash_in

        open_trades, done, cash_in = exits(open_trades)
        cash += cash_in
        closed.extend(done)
        if overlay is not None and hasattr(overlay, "on_close"):
            for t in done:
                overlay.on_close(t, i)
        if switch is not None:
            shadows, done, _ = exits(shadows)
            for t in done:
                switch.record(t, i)

        # mark-to-market at the open for the risk gate
        mtm_open = sum(
            t.sign * _value(t, float(bars[t.symbol]["open"]), day, vol_for(t.symbol), bt, book, "o") * 100 * t.qty
            for t in open_trades if t.symbol in bars
        )
        equity_open = cash + mtm_open
        start_of_day = agent_curve[-1] if agent_curve else bt.starting_equity
        dd_now, bounce = peak_and_bounce([bt.starting_equity] + agent_curve, equity_open)  # known today

        opened_today = 0
        entries = [(fc, None) for fc in sorted(pending, key=lambda f: -abs(f.p_up - 0.5))]
        if overlay is not None:
            overlay.open_trades = open_trades          # lets an overlay see what is open (e.g. "only when idle")
            extra = overlay.extra(i, day, pending)
            entries = [] if overlay.only_extra else [(f, None) for f in (overlay.adjust(i, day, fc) for fc, _ in entries) if f]
            entries += extra
        for fc, own in entries:
            if fc.symbol not in bars or opened_today >= strategy.max_new_trades_per_day:
                continue
            spot = float(bars[fc.symbol]["open"])
            vol = vol_for(fc.symbol)
            sp, style = (own, "extra") if own is not None else (strategy, "")
            if own is not None and hasattr(overlay, "entry_vol"):   # e.g. options cost more before earnings
                vol = overlay.entry_vol(fc, vol, sp.target_dte)
            if switch is not None and own is None:
                for name, p in switch.styles.items():   # every style trades on paper, one contract, no limits
                    sh = _price_trade(fc, spot, p, day, i, vol, bt, book)
                    if sh is not None:
                        sh.style, sh.params = name, p
                        switch.note_entry(sh, feat[fc.symbol].loc[fc.date] if fc.date in feat[fc.symbol].index else None)
                        shadows.append(sh)
                style = switch.choose(i, fc, feat[fc.symbol].loc[:fc.date])
                sp = switch.styles[style]
            t = _price_trade(fc, spot, sp, day, i, vol, bt, book)
            if t is None:
                continue
            n_open = len(open_trades)
            if getattr(overlay, "own_slots", False):   # the overlay's extra trades do not take the main strategy's slots;
                if n_open >= risk.max_open_positions:  # the contest's limit on all positions still applies
                    continue
                n_open = sum(1 for o in open_trades if (o.style == "extra") == (own is not None))
            gate = check_trade(
                equity_open, start_of_day, n_open, max_loss_per_share(t.structure, t.entry_price, t.width),
                already_holding_symbol=own is None and any(t.symbol == fc.symbol and t.style != "extra" for t in open_trades),
                limits=risk, params=sp, risk_pct=risk_fraction(fc.p_up, sp, dd_now, bounce),
                open_risk=sum(t.max_loss for t in open_trades),
            )
            row = fc_index.get((fc.date, fc.symbol))
            if row is not None:
                row["traded"] = gate.allowed
            if not gate.allowed:
                continue
            t.qty, t.style, t.params = gate.qty, style, (sp if (switch is not None or own is not None) else None)
            cash -= t.sign * t.entry_price * 100 * gate.qty
            open_trades.append(t)
            opened_today += 1

        # --- today's close: mark equity, then forecast for tomorrow
        mtm = sum(
            t.sign * _value(t, float(prices[t.symbol].loc[:day]["close"].iloc[-1]), day,
                            _iv(float(feat[t.symbol].loc[:day]["vol_20"].iloc[-1]), bt), bt, book, "c") * 100 * t.qty
            for t in open_trades
        )
        equity = cash + mtm
        # daily loss guard (config.GuardLimits): live, positions are closed as soon as the day's loss reaches the
        # stop (checked every 15 minutes). The backtest only sees closes, so it closes them at the close: the
        # day's loss here is what a whole bad day costs, which is the cautious way round.
        from . import config as _cfg
        if open_trades and start_of_day > 0 and equity / start_of_day - 1 <= -_cfg.GUARD.stop_pct:
            for t in open_trades:
                v = _value(t, float(prices[t.symbol].loc[:day]["close"].iloc[-1]), day,
                           _iv(float(feat[t.symbol].loc[:day]["vol_20"].iloc[-1]), bt), bt, book, "c")
                cash += _close(t, v, day, "daily loss guard", bt)
                t.exit_idx = i
                closed.append(t)
                if overlay is not None and hasattr(overlay, "on_close"):
                    overlay.on_close(t, i)
            open_trades = []
            equity = cash
        pot = 0.0
        if skim:
            spy_close = float(prices["SPY"].loc[:day]["close"].iloc[-1]) if "SPY" in prices else None
            month_end = i == len(window) - 1 or window[i + 1].month != day.month
            if month_end and spy_close:
                profit = equity - month_start
                if profit > 0 and i < len(window) - 1:
                    amount = min(skim * profit, max(cash, 0.0))
                    cash -= amount
                    equity -= amount
                    pot_shares += amount / spy_close
                    skimmed += amount
                month_start = equity
            pot = pot_shares * spy_close if spy_close else 0.0
        agent_curve.append(equity)
        curve.append((day, equity + pot))

        if model is None or i - last_fit >= retrain_every:
            model = model_factory().fit(data, as_of=day)
            last_fit = i
        today_rows = data[(data["date"] == day) & data["symbol"].isin(list(prices))]
        pending = model.forecast(today_rows) if len(today_rows) else []
        if overlay is not None:
            overlay.observe(i, day, pending, today_rows)
        for fc, (_, r) in zip(pending, today_rows.iterrows()):
            row = {"date": day, "symbol": fc.symbol, "p_up": fc.p_up, "y": r["y"], "traded": False}
            fc_rows.append(row)
            fc_index[(fc.date, fc.symbol)] = row

    # close anything still open at the last close
    last = window[-1]
    for t in open_trades:
        spot = float(prices[t.symbol].loc[:last]["close"].iloc[-1])
        v = _value(t, spot, last, _iv(float(feat[t.symbol].loc[:last]["vol_20"].iloc[-1]), bt), bt, book, "c")
        t.exit_price, t.exit_date, t.reason = v, last, "end of backtest"
        closed.append(t)

    curve_s = pd.Series({d: v for d, v in curve}).sort_index()
    fc_df = pd.DataFrame(fc_rows)
    tr_df = pd.DataFrame([{**{k: v for k, v in t.__dict__.items() if k != "params"}, "pnl": t.pnl} for t in closed])
    if tr_df.empty:
        tr_df = pd.DataFrame(columns=["pnl", "entry_date"])

    full = scoring.metrics(curve_s, fc_df, tr_df)
    bounds = window_bounds(window, windows)
    wins = []
    for k, (a, b) in enumerate(bounds):
        m = _slice_metrics(curve_s, fc_df, tr_df, a, b)
        wins.append({"window": k + 1, "start": str(a.date()), "end": str(b.date()),
                     "holdout": k == len(bounds) - 1, "score": scoring.score(m),
                     "total_return": m.get("total_return"), "max_drawdown": m.get("max_drawdown"),
                     "trades": m.get("trades"), "win_rate": m.get("win_rate"), "accuracy": m.get("accuracy")})
    lock_start, lock_end = bounds[-1]
    locked = _slice_metrics(curve_s, fc_df, tr_df, lock_start, lock_end)
    prelock = scoring.metrics(
        curve_s[curve_s.index < lock_start],
        fc_df[fc_df["date"] < lock_start] if len(fc_df) else fc_df,
        tr_df[pd.to_datetime(tr_df["entry_date"]) < lock_start] if len(tr_df) else tr_df,
    )
    from dataclasses import asdict
    pricing = {"option_prices": "real" if book is not None else "model"}
    if book is not None:
        d = {k: book.stats.get(k, 0) - stats0.get(k, 0) for k in ("entries_real", "entries_model")}
        n_real = int(tr_df["occ"].astype(str).str.len().gt(0).sum()) if "occ" in tr_df else 0
        # trades entered inside the real-price record, and the add-on's own trades ("extra", from an overlay), so a
        # line is only called real when its trades really were (Kirsten, 2026-11-29: no promotion on estimates)
        in_real = pd.to_datetime(tr_df["entry_date"]) >= book.start if len(tr_df) else pd.Series(dtype=bool)
        has_occ = tr_df["occ"].astype(str).str.len().gt(0) if "occ" in tr_df else pd.Series(False, index=tr_df.index)
        extra = (tr_df["style"] == "extra") if "style" in tr_df else pd.Series(False, index=tr_df.index)
        pricing.update(real_from=str(book.start.date()), entries_real=d["entries_real"], entries_model=d["entries_model"],
                       trades=int(len(tr_df)), trades_real_priced=n_real,
                       trades_in_real_period=int(in_real.sum()) if len(tr_df) else 0,
                       extra_trades_in_real_period=int((in_real & extra).sum()) if len(tr_df) else 0,
                       extra_trades_real_priced=int((has_occ & extra).sum()) if len(tr_df) else 0,
                       failed_requests=book.stats.get("failed_requests", 0) - stats0.get("failed_requests", 0),
                       note="single options priced from real Alpaca option bars from real_from on; earlier periods, "
                            "spreads and days with no real trade use the Black-Scholes estimate")
    spy = learn.get("SPY")
    spy_return = None
    if spy is not None:
        px = spy["close"].reindex(curve_s.index).ffill().dropna()
        if len(px) > 1:
            spy_return = round(float(px.iloc[-1] / px.iloc[0] - 1), 6)
    return {
        "model": f"{model_factory.name}/{model_factory.version}",
        "pricing": pricing,
        "spy_return": spy_return,          # S&P (SPY) bought and held over the same days: the benchmark to beat
        "model_key": getattr(model_factory, "key", model_factory.name),
        "symbols": list(prices),
        "train_symbols": sorted(learn),
        "strategy": asdict(strategy),
        "period": [str(window[0].date()), str(window[-1].date())],
        "locked_test_period": [str(lock_start.date()), str(window[-1].date())],
        "full": full,
        "locked": locked,
        "prelock": prelock,
        "windows": wins,
        "wf_score": scoring.mean_window_score(wins),
        "dev_score": scoring.mean_window_score(wins, include_holdout=False),
        "score": scoring.score(full),
        "locked_score": scoring.score(locked),
        "skim": ({"rate": skim, "skimmed": round(float(skimmed), 2), "agent_end": round(float(agent_curve[-1]), 2),
                  "pot_end": round(float(curve[-1][1] - agent_curve[-1]), 2)} if skim else None),
        "_curve": curve_s,
        "_trades": tr_df,
        "_forecasts": fc_df,
    }


def rank_key(res: dict) -> tuple:
    """Higher mean walk-forward window score first; ties go to the smaller drawdown (contest tie-break)."""
    return (res["wf_score"], res["full"].get("max_drawdown") or 0.0)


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
    if args.source != "synthetic":
        from .events import prefetch_earnings
        prefetch_earnings(list(allp))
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
        print(f"{key}: wf_score={res['wf_score']} score={res['score']} holdout={res['locked_score']} "
              f"acc={res['full']['accuracy']:.3f} dd={res['full'].get('max_drawdown', 0):.3f} "
              f"trades={res['full']['trades']} ({res['runtime_seconds']}s)")

    public = {k: {f: v for f, v in r.items() if not f.startswith("_")} for k, r in results.items()}
    best = max(results, key=lambda k: rank_key(results[k]))
    from datetime import datetime, timezone
    comparison = {"generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                  "ranked_by": "mean walk-forward window score, then lower max drawdown",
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
