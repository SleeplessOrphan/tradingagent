"""Risk gate. Every trade passes through here; limits come from config.RISK (frozen)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import RISK, RiskLimits


@dataclass
class GateResult:
    allowed: bool
    qty: int
    reason: str


def daily_loss_hit(equity: float, start_of_day_equity: float, limits: RiskLimits = RISK) -> bool:
    if start_of_day_equity <= 0:
        return True
    return (equity - start_of_day_equity) / start_of_day_equity <= -limits.daily_loss_stop_pct


def check_trade(
    equity: float,
    start_of_day_equity: float,
    open_positions: int,
    debit_per_share: float,
    already_holding_symbol: bool = False,
    limits: RiskLimits = RISK,
) -> GateResult:
    """Return how many spreads may be bought (0 if blocked) and why."""
    if daily_loss_hit(equity, start_of_day_equity, limits):
        return GateResult(False, 0, "daily loss stop hit")
    if open_positions >= limits.max_open_positions:
        return GateResult(False, 0, f"already {open_positions} open positions")
    if already_holding_symbol:
        return GateResult(False, 0, "already holding a spread on this symbol")
    if debit_per_share <= 0:
        return GateResult(False, 0, "invalid price")
    max_loss_per_spread = debit_per_share * 100  # a debit spread can lose at most its cost
    budget = equity * limits.max_risk_per_trade_pct
    qty = math.floor(budget / max_loss_per_spread)
    if qty < 1:
        return GateResult(False, 0, "one spread exceeds the per-trade risk budget")
    return GateResult(True, qty, "ok")


def must_close(days_to_expiry: int, trading_days_held: int, hold_days: int,
               limits: RiskLimits = RISK) -> str | None:
    if days_to_expiry <= limits.close_before_expiry_days:
        return "near expiry"
    if trading_days_held >= hold_days:
        return "holding period over"
    return None
