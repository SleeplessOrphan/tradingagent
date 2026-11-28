"""Turn a forecast into a trade idea, using the strategy chosen by the trading model.

Bullish forecast:  debit -> buy a call vertical;  credit -> sell a put vertical;  single -> buy a call.
Bearish forecast:  debit -> buy a put vertical;   credit -> sell a call vertical;  single -> buy a put.
Every way the worst case is fixed when the trade opens (debit or premium paid, or width minus credit),
so risk per trade is capped. Options are never sold on their own (no unlimited-risk trades). A challenger may override any StrategyParams field with a class attribute

    strategy = {"structure": "credit", "spread_width_pct": 0.03, "profit_take_pct": 0.5, ...}

`resolve` validates those overrides: unknown keys are ignored, and every value is clamped to BOUNDS
and to the contest ceilings in config.RISK.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

from .config import RISK, STRATEGY, RiskLimits, StrategyParams
from .model import Forecast

# (min, max) for numbers, a set of choices for strings, bool for flags. None allowed where noted.
BOUNDS: dict = {
    "horizon_days": (1, 20),
    "up_threshold": (0.50, 0.95),
    "down_threshold": (0.05, 0.50),
    "direction": {"both", "long_only", "short_only"},
    "structure": {"debit", "credit", "single"},
    "strike_offset_pct": (-0.10, 0.15),
    "spread_width_pct": (0.005, 0.25),
    "target_dte": (3, 60),
    "min_dte": (1, 60),
    "max_dte": (3, 90),
    "hold_days": (1, 40),
    "profit_take_pct": (0.05, 1.0),      # or None
    "stop_loss_pct": (0.05, 1.0),        # or None
    "credit_stop_multiple": (0.25, 10.0),  # or None (credit spreads only)
    "max_debit_to_width": (0.05, 0.95),
    "max_premium_pct": (0.002, 0.20),
    "min_credit_to_width": (0.05, 0.95),
    "risk_per_trade_pct": (0.001, None),  # max from RISK
    "size_by_confidence": bool,
    "dd_brake_pct": (0.01, 0.5),         # or None (off)
    "dd_brake_size": (0.0, 1.0),
    "dd_brake_release": (0.005, 0.5),    # or None
    "max_open_positions": (1, None),      # max from RISK
    "max_new_trades_per_day": (1, 10),
    "daily_loss_stop_pct": (0.005, None),  # max from RISK
}
OPTIONAL = {"profit_take_pct", "stop_loss_pct", "credit_stop_multiple", "dd_brake_pct", "dd_brake_release"}
CREDIT_PROFIT_TAKE = 0.5   # default profit-take for credit spreads: keep half the credit, then close
_CEILING = {"risk_per_trade_pct": "max_risk_per_trade_pct", "max_open_positions": "max_open_positions",
            "daily_loss_stop_pct": "daily_loss_stop_pct"}


def resolve(overrides: dict | None, base: StrategyParams = STRATEGY,
            risk: RiskLimits = RISK) -> tuple[StrategyParams, list[str]]:
    """Base strategy + a model's overrides, made safe. Returns (params, problems found)."""
    problems: list[str] = []
    names = {f.name: f for f in fields(StrategyParams)}
    out: dict = {}
    for k, v in (overrides or {}).items():
        if k not in names:
            problems.append(f"unknown strategy setting {k!r} (ignored)")
            continue
        b = BOUNDS[k]
        default = getattr(base, k)
        if v is None and k in OPTIONAL:
            out[k] = None
        elif isinstance(b, set):
            if v in b:
                out[k] = v
            else:
                problems.append(f"{k}={v!r} must be one of {sorted(b)} (kept {default!r})")
        elif b is bool:
            if isinstance(v, bool):
                out[k] = v
            else:
                problems.append(f"{k} must be True or False")
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                problems.append(f"{k}={v!r} must be a number (kept {default!r})")
                continue
            lo, hi = b
            if hi is None:
                hi = getattr(risk, _CEILING[k])
            c = min(max(v, lo), hi)
            if c != v:
                problems.append(f"{k}={v} is outside [{lo}, {hi}], clamped to {c}")
            out[k] = int(round(c)) if isinstance(default, int) and not isinstance(default, bool) else float(c)
    p = replace(base, **out)
    if p.structure == "credit" and "profit_take_pct" not in out and p.profit_take_pct is None:
        p = replace(p, profit_take_pct=CREDIT_PROFIT_TAKE)
    # contest ceilings apply to the base too
    for k, ceiling in _CEILING.items():
        cap = getattr(risk, ceiling)
        if getattr(p, k) > cap:
            p = replace(p, **{k: cap})
    if p.down_threshold > p.up_threshold:
        problems.append("down_threshold above up_threshold; using the defaults")
        p = replace(p, up_threshold=base.up_threshold, down_threshold=base.down_threshold)
    if not p.min_dte <= p.target_dte <= p.max_dte:
        problems.append("need min_dte <= target_dte <= max_dte; widened min/max around target_dte")
        p = replace(p, min_dte=min(p.min_dte, p.target_dte), max_dte=max(p.max_dte, p.target_dte))
    return p, problems


def for_model(model_or_cls, base: StrategyParams = STRATEGY) -> StrategyParams:
    """The strategy a model trades with (built-in models use the defaults)."""
    params, _ = resolve(getattr(model_or_cls, "strategy", None), base)
    return params


@dataclass
class TradeIdea:
    symbol: str
    kind: str            # option type: "call" or "put"
    p_up: float
    confidence: float
    long_strike_target: float   # the leg we BUY
    short_strike_target: float  # the leg we SELL
    structure: str = "debit"    # debit | credit
    bullish: bool = True


def decide(fc: Forecast, spot: float, params: StrategyParams = STRATEGY) -> TradeIdea | None:
    if fc.p_up >= params.up_threshold and params.direction != "short_only":
        bullish = True
    elif fc.p_up <= params.down_threshold and params.direction != "long_only":
        bullish = False
    else:
        return None
    w, off = params.spread_width_pct, params.strike_offset_pct
    if params.structure in ("debit", "single"):
        kind = "call" if bullish else "put"
        sgn = 1 if bullish else -1          # calls: strikes above spot; puts: below
        buy = spot * (1 + sgn * off)
        sell = buy * (1 + sgn * w) if params.structure == "debit" else buy   # single: one leg only
    else:
        kind = "put" if bullish else "call"
        sgn = -1 if bullish else 1          # sold leg out of the money, bought leg further out
        sell = spot * (1 + sgn * off)
        buy = sell * (1 + sgn * w)
    return TradeIdea(fc.symbol, kind, fc.p_up, fc.confidence, buy, sell, params.structure, bullish)


def strike_grid(spot: float) -> float:
    """Typical listed strike spacing, used when simulating strikes in the backtest."""
    if spot < 25:
        return 0.5
    if spot < 200:
        return 1.0
    return 5.0


def round_strikes(idea: TradeIdea, spot: float) -> tuple[float, float]:
    """(bought strike, sold strike) on the listed grid, with at least one step of width.
    A single option has no sold leg: both values are the bought strike."""
    step = strike_grid(spot)
    long_k = round(idea.long_strike_target / step) * step
    if idea.structure == "single":
        return long_k, long_k
    short_k = round(idea.short_strike_target / step) * step
    if short_k == long_k:
        direction = 1 if idea.short_strike_target > idea.long_strike_target else -1
        if idea.short_strike_target == idea.long_strike_target:
            direction = 1 if idea.kind == "call" else -1
        short_k = long_k + direction * step
    return long_k, short_k


def risk_fraction(p_up: float, params: StrategyParams, drawdown: float = 0.0, bounce: float = 0.0) -> float:
    """Share of equity to put at risk on this trade. drawdown = how far equity is below its peak (0.06 = 6%);
    bounce = how far equity is above its lowest point since that peak (0.02 = 2%)."""
    r = params.risk_per_trade_pct
    if params.size_by_confidence:
        r *= min(max(abs(p_up - 0.5) / 0.2, 0.25), 1.0)
    if params.dd_brake_pct is not None and drawdown >= params.dd_brake_pct:
        if params.dd_brake_release is None or bounce < params.dd_brake_release:
            r *= params.dd_brake_size
    return r


def drawdown_from(peak: float | None, equity: float) -> float:
    return max(0.0, 1 - equity / peak) if peak and peak > 0 else 0.0


def peak_and_bounce(history: list[float], now: float) -> tuple[float, float]:
    """(drawdown from the peak, bounce off the low since that peak) for equity values oldest first plus now."""
    vals = [v for v in history if v and v > 0] + [now]
    k = max(range(len(vals)), key=lambda j: (vals[j], j))
    low = min(vals[k:])
    return drawdown_from(vals[k], now), (now / low - 1 if low > 0 else 0.0)


def max_loss_per_share(structure: str, price: float, width: float) -> float:
    """Debit / single: what was paid. Credit: width minus the credit received."""
    return max(width - price, 0.0) if structure == "credit" else price


def exit_reason(structure: str, entry: float, value: float, width: float, params_pt: float | None,
                params_sl: float | None, credit_stop_x: float | None = None) -> str | None:
    """Profit-take / stop-loss on the position's current value (per share, before slippage).
    For a single option the "max profit" used for profit_take_pct is the premium paid (0.5 = +50%).
    credit_stop_x (credit spreads only): close once the loss reaches this many times the credit."""
    if structure == "single":
        gain, max_gain, max_loss = value - entry, entry, entry
    elif structure == "debit":
        gain, max_gain, max_loss = value - entry, width - entry, entry
    else:
        gain, max_gain, max_loss = entry - value, entry, width - entry
    if params_pt is not None and max_gain > 0 and gain >= params_pt * max_gain:
        return "profit target"
    if params_sl is not None and max_loss > 0 and -gain >= params_sl * max_loss:
        return "stop loss"
    if structure == "credit" and credit_stop_x is not None and entry > 0 and -gain >= credit_stop_x * entry:
        return "stop loss"
    return None
