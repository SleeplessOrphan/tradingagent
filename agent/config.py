"""Settings for the agent.

RISK LIMITS AND THE LOCKED TEST PERIOD ARE PROTECTED.
Only a human may change them. The Phase 2 self-improvement loop may change
forecasting code but must never edit this file (enforced in review / CODEOWNERS).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
SCORE_DIR = ROOT / "scores"
STATE_DIR = ROOT / "state"
CACHE_DIR = ROOT / "data" / "cache"

# Symbols the agent trades.
WATCHLIST: tuple[str, ...] = ("SPY", "QQQ", "AAPL", "MSFT", "NVDA")

# Symbols the models learn from (more history for data-hungry models like TFT).
# Forecasts and trades are still only made for WATCHLIST.
TRAIN_UNIVERSE: tuple[str, ...] = WATCHLIST + (
    "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLY", "XLI",
    "AMZN", "GOOGL", "META", "AMD", "AVGO", "TSLA", "JPM", "COST", "NFLX", "ORCL",
)

# Years of daily history loaded for training in the live run.
LIVE_TRAIN_YEARS: float = 7.0

# Which model trades live comes from scores/champion.json; this is the fallback.
DEFAULT_MODEL = "logreg"


@dataclass(frozen=True)
class RiskLimits:
    """Hard limits. Frozen: code cannot loosen them at runtime."""

    max_risk_per_trade_pct: float = 0.02   # at most 2% of equity at risk per spread
    max_open_positions: int = 5            # at most 5 open spreads
    daily_loss_stop_pct: float = 0.03      # no new trades after a 3% loss on the day
    close_before_expiry_days: int = 2      # close spreads with <= 2 calendar days left


@dataclass(frozen=True)
class StrategyParams:
    """Tunable strategy settings (Phase 2 may propose changes to these)."""

    horizon_days: int = 5                  # forecast horizon, trading days
    up_threshold: float = 0.58             # P(up) at or above this -> call spread
    down_threshold: float = 0.42           # P(up) at or below this -> put spread
    target_dte: int = 21                   # preferred days to expiry at entry
    min_dte: int = 10
    max_dte: int = 40
    spread_width_pct: float = 0.05         # short strike ~5% away from spot
    hold_days: int = 5                     # exit after this many trading days
    max_debit_to_width: float = 0.75       # skip spreads that cost > 75% of their max value


@dataclass(frozen=True)
class BacktestParams:
    years: float = 3.0                     # replay window
    warmup_years: float = 4.0              # extra history before the window for training
    retrain_every: int = 21                # trading days between refits
    starting_equity: float = 100_000.0
    risk_free_rate: float = 0.04
    iv_multiplier: float = 1.15            # implied vol ~ realised vol x this
    iv_floor: float = 0.12
    slippage_pct: float = 0.03             # paid on entry and exit, as fraction of spread price
    # LOCKED TEST PERIOD: the most recent N trading days of the replay.
    # Never used for training decisions in Phase 2. Human-only change.
    locked_test_days: int = 126


@dataclass(frozen=True)
class ImproveLimits:
    """Phase 2 self-improvement loop limits. PROTECTED: human-only."""

    gate_margin: float = 0.005             # challenger locked score must beat champion by at least this much
    margin_growth: float = 0.0             # optional: x (1 + margin_growth x ln(1 + challengers judged since the
                                           # last promotion)); 0 = fixed margin (Kirsten chose speed, 2026-11-28)
    prelock_tolerance: float = 0.02        # and may not be worse than this on the pre-lock period (overfit guard)
    min_thirds_won: int = 2                # and must beat the champion in at least 2 of the 3 thirds of the locked period
    monthly_ai_budget_usd: float = 25.0    # hard monthly AI spending cap for the loop
    total_ai_budget_usd: float = 25.0      # all-time cap: cycles run back to back until it is used, then STOP
                                           # (no automatic restart next month). Kirsten raises it to continue.
    max_live_switches_per_day: int = 4     # how often per day the TRADED model may follow a new champion
    max_coder_rounds: int = 2              # first build + one repair after a failed check
    eval_timeout_seconds: int = 3600       # challenger evaluation subprocess time limit


RISK = RiskLimits()
STRATEGY = StrategyParams()
BACKTEST = BacktestParams()
IMPROVE = ImproveLimits()
