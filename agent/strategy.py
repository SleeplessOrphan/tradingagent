"""Turn a forecast into a trade idea.

Confident up   -> buy a call debit spread (long near-the-money call, short higher call).
Confident down -> buy a put debit spread (long near-the-money put, short lower put).
Otherwise      -> no trade.
A debit spread's worst case is the debit paid, so risk per trade is capped.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import STRATEGY, StrategyParams
from .model import Forecast


@dataclass
class TradeIdea:
    symbol: str
    kind: str            # "call" or "put"
    p_up: float
    confidence: float
    long_strike_target: float
    short_strike_target: float


def decide(fc: Forecast, spot: float, params: StrategyParams = STRATEGY) -> TradeIdea | None:
    w = params.spread_width_pct
    if fc.p_up >= params.up_threshold:
        return TradeIdea(fc.symbol, "call", fc.p_up, fc.confidence, spot, spot * (1 + w))
    if fc.p_up <= params.down_threshold:
        return TradeIdea(fc.symbol, "put", fc.p_up, fc.confidence, spot, spot * (1 - w))
    return None


def strike_grid(spot: float) -> float:
    """Typical listed strike spacing, used when simulating strikes in the backtest."""
    if spot < 25:
        return 0.5
    if spot < 200:
        return 1.0
    return 5.0


def round_strikes(idea: TradeIdea, spot: float) -> tuple[float, float]:
    step = strike_grid(spot)
    long_k = round(idea.long_strike_target / step) * step
    short_k = round(idea.short_strike_target / step) * step
    if short_k == long_k:  # make sure the spread has width
        short_k = long_k + step if idea.kind == "call" else long_k - step
    return long_k, short_k
