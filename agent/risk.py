"""Risk gate. Every trade passes through here.

The strategy (StrategyParams, which a challenger may tune) sets the working limits; the contest
ceilings in config.RISK (frozen) always win, so no strategy can loosen them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import RISK, STRATEGY, RiskLimits, StrategyParams


@dataclass
class GateResult:
    allowed: bool
    qty: int
    reason: str


def daily_loss_hit(equity: float, start_of_day_equity: float, limits: RiskLimits = RISK,
                   params: StrategyParams = STRATEGY) -> bool:
    if start_of_day_equity <= 0:
        return True
    from . import config
    stop = min(params.daily_loss_stop_pct, limits.daily_loss_stop_pct, config.GUARD.stop_pct)
    return (equity - start_of_day_equity) / start_of_day_equity <= -stop


def check_trade(
    equity: float,
    start_of_day_equity: float,
    open_positions: int,
    max_loss_per_share: float,
    already_holding_symbol: bool = False,
    limits: RiskLimits = RISK,
    params: StrategyParams = STRATEGY,
    risk_pct: float | None = None,
    open_risk: float = 0.0,
) -> GateResult:
    """How many spreads may be opened (0 if blocked) and why.

    max_loss_per_share: worst case per share (debit paid, or width minus credit).
    risk_pct: share of equity to risk on this trade (default params.risk_per_trade_pct).
    open_risk: dollars already at risk in open spreads.
    """
    if daily_loss_hit(equity, start_of_day_equity, limits, params):
        return GateResult(False, 0, "daily loss stop hit")
    max_open = min(params.max_open_positions, limits.max_open_positions)
    if open_positions >= max_open:
        return GateResult(False, 0, f"already {open_positions} open positions")
    if already_holding_symbol:
        return GateResult(False, 0, "already holding a spread on this symbol")
    if max_loss_per_share <= 0:
        return GateResult(False, 0, "invalid price")
    max_loss_per_spread = max_loss_per_share * 100
    pct = min(risk_pct if risk_pct is not None else params.risk_per_trade_pct, limits.max_risk_per_trade_pct)
    from . import config   # the daily loss guard's cap on total open risk (config.GuardLimits)
    total = min(limits.max_total_risk_pct, config.GUARD.max_open_risk_pct)
    budget = min(equity * pct, equity * total - open_risk)
    qty = math.floor(budget / max_loss_per_spread) if budget > 0 else 0
    if qty < 1:
        return GateResult(False, 0, "one spread exceeds the risk budget")
    return GateResult(True, qty, "ok")


def must_close(days_to_expiry: int, trading_days_held: int, hold_days: int,
               limits: RiskLimits = RISK) -> str | None:
    if days_to_expiry <= limits.close_before_expiry_days:
        return "near expiry"
    if trading_days_held >= hold_days:
        return "holding period over"
    return None
