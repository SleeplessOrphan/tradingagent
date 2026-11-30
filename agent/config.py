"""Settings for the agent.

Kirsten can change anything here. The self-improvement loop cannot: an AI-written challenger may
choose its own strategy (spread type, strikes, filters, sizing) through StrategyParams, but only
inside the contest ceilings in RiskLimits, and it can never touch the scoring, the walk-forward
windows or the AI budget, so it cannot game its own score.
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
    """Contest ceilings (every trade is an options spread; max position size; max daily loss).
    Frozen: a strategy may choose tighter values but never looser ones."""

    max_risk_per_trade_pct: float = 0.05   # max position size: at most 5% of equity can be lost on one spread
    max_open_positions: int = 10           # at most 10 open spreads
    max_total_risk_pct: float = 0.25       # at most 25% of equity at risk across all open spreads
    daily_loss_stop_pct: float = 0.05      # max daily loss: no new trades after this loss on the day
    close_before_expiry_days: int = 2      # close spreads with <= 2 calendar days left (no assignment risk)


@dataclass(frozen=True)
class StrategyParams:
    """How forecasts become trades. Every challenger may override any of these (see strategy.resolve);
    values outside strategy.BOUNDS are clamped, and the RiskLimits ceilings always apply."""

    horizon_days: int = 5                  # forecast horizon, trading days
    up_threshold: float = 0.58             # P(up) at or above this -> bullish spread
    down_threshold: float = 0.42           # P(up) at or below this -> bearish spread
    direction: str = "both"                # both | long_only | short_only
    structure: str = "debit"               # debit: buy call/put vertical; credit: sell put/call vertical;
                                           # single: buy one call/put (no second leg; max loss = premium)
    strike_offset_pct: float = 0.0         # first strike vs spot, in the trade's favour (+ = further out of the money)
    spread_width_pct: float = 0.05         # distance between the two strikes, as a fraction of spot
    target_dte: int = 21                   # preferred days to expiry at entry
    min_dte: int = 10
    max_dte: int = 40
    hold_days: int = 5                     # exit after this many trading days
    profit_take_pct: float | None = None   # close once this fraction of the max profit is made (None = off)
    stop_loss_pct: float | None = None     # close once this fraction of the max loss is lost (None = off)
    # Credit spreads only: unless a strategy sets profit_take_pct itself, take profit at 50% of the credit
    # (strategy.CREDIT_PROFIT_TAKE), and close if the loss reaches this many times the credit received.
    credit_stop_multiple: float | None = 2.0
    max_debit_to_width: float = 0.75       # debit: skip spreads that cost > 75% of their max value
    max_premium_pct: float = 0.05          # single: skip options costing more than 5% of the share price
    min_credit_to_width: float = 0.20      # credit: skip spreads that pay < 20% of their width
    risk_per_trade_pct: float = 0.02       # equity at risk per spread (capped by RiskLimits)
    size_by_confidence: bool = False       # scale risk with |p_up - 0.5| (25%..100% of risk_per_trade_pct)
    dd_brake_pct: float | None = None      # drawdown brake: once equity is this far below its peak (0.05 = 5%)...
    dd_brake_size: float = 0.5             # ...bet only this share of the usual size, until equity recovers above that line
    dd_brake_release: float | None = None  # ...or until equity has bounced this much off its low (0.02 = 2%; None = off)
    max_open_positions: int = 5            # capped by RiskLimits
    max_new_trades_per_day: int = 5
    daily_loss_stop_pct: float = 0.03      # capped by RiskLimits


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
    # Option prices: "real" = real Alpaca option bars for single options from real_prices_from on (committed cache in
    # data/real_options/, new contracts downloaded when keys are set), Black-Scholes before that, for spreads and on days
    # with no real trade. "model" = Black-Scholes everywhere (the old way). Kirsten, 2026-11-29: score against real prices.
    option_prices: str = "real"
    real_prices_from: str = "2024-01-02"


@dataclass(frozen=True)
class ImproveLimits:
    """Self-improvement loop limits. The loop cannot change these; Kirsten can."""

    # Gate: challengers are scored on `wf_windows` consecutive walk-forward windows of the replay.
    # The last window is the holdout: the planner never sees it and variants are not chosen on it.
    wf_windows: int = 6                    # 3 years / 6 = ~126 trading days each
    gate_margin: float = 0.002             # mean window score must beat the champion's by this much
    min_windows_won: int = 3               # and beat the champion in at least this many windows
    holdout_tolerance: float = 0.01        # and be no more than this much worse on the holdout window
    drawdown_tolerance: float = 0.05       # and have a full-period max drawdown at most 5 points bigger (Kirsten, 2026-11-28)
    window_tolerance: float = 0.03         # a window more than this much below the champion is flagged ...
    window_blocks: bool = False            # ... but no longer blocks (Kirsten, 2026-11-29: "should that stop us using
                                           # the overall best model based on outcome - no"); it goes to the switching work
    # Real prices only (Kirsten, 2026-11-29: "No model will be promoted on estimated prices ever"). The gate replays
    # only the stretch with real option prices (BacktestParams.real_prices_from on, ~2.9 years), and both the
    # champion and the challenger must have at least `min_real_share` of their trades priced from real option bars.
    promote_on_real_prices_only: bool = True
    min_real_share: float = 0.9
    real_fetch_passes: int = 2             # download missing real prices, then evaluate again, at most this often
    confirm_years: float = 5.0          # the same gate is also run on 5 years (includes 2022) for a challenger that
                                         # passed. Information only since 2026-11-29 (Kirsten: the 5 years are mostly
                                         # estimated prices, so they must not decide a promotion): confirm_blocks
    confirm_blocks: bool = False
    # Several start dates (Kirsten, 2026-11-29: "Yes please"). Moving the replay's first day by 2 trading days moved
    # v9 from +24% to +54%: the walk-forward model learns from slightly different data and picks other trades. So a
    # challenger the adversary approved is replayed from each start below (trading days after the first real-price
    # day, so every start stays on real prices) and is promoted only if it passes the gate from at least
    # `multi_start_min_pass` of them AND its average delta over all starts beats `gate_margin`.
    multi_start_offsets: tuple = (0, 2, 5, 10, 15)
    multi_start_min_pass: int = 3
    # AI budget per calendar month (UTC), loop + live AI Judges together. Kirsten, 30 Nov 2026: "$50" for the rest of
    # November, then "Let's just do 25" a month from 1 December; the loop keeps running into each new month.
    # (Until 30 Nov there was a $25 all-time cap and the loop stopped for good when it was used.)
    monthly_ai_budget_usd: float = 25.0
    monthly_ai_budget_overrides: tuple = (("2026-11", 50.0),)
    budget_reserve_usd: float = 1.00       # a call is only made if its worst-case cost plus $1 still fits under the cap
                                           # ($1 covers what the loop and the trading runs spend at the same time)
    judge_reserve_usd: float = 5.00        # kept back for the live AI Judges (accounts 2 and 3): the loop stops this far
                                           # short of the caps, less what the Judges have already spent (Kirsten, 2026-11-28)
    tier_hours: float = 24.0               # model tier steps up (cheap -> mid -> strong) every 24 hours
    max_live_switches_per_day: int = 4     # how often per day the TRADED model may follow a new champion
    max_coder_rounds: int = 2              # first build + one repair after a failed check
    eval_timeout_seconds: int = 3600       # challenger evaluation subprocess time limit


@dataclass(frozen=True)
class GuardLimits:
    """Daily loss guard (Kirsten, 2026-11-29: stay inside the contest's 5% max daily loss). Applies to every
    account, live and in backtests. TO BE REVIEWED AFTER THE CONTEST, once the other fixes are in.

    - stop_pct: at this loss on the day (vs yesterday's close), no new trades, and every open position is
      closed, biggest losers first. Checked every 15 minutes while the market is open (guard.yml) and in every
      trading run. 4% leaves room under the contest's 5% for fast markets and late fills.
    There is deliberately NO cap on total open risk: a blanket cap cost profit on every day to fix a handful of
    bad ones (Kirsten chose "close at -4%, no cap", 2026-11-29). Normal days trade exactly as before."""

    stop_pct: float = 0.04


RISK = RiskLimits()
GUARD = GuardLimits()


def research_without_guard() -> None:
    """For research lines only (Kirsten, 2026-11-29): turn the daily loss guard off in THIS process, e.g. a
    "5% per trade, no brakes" chart line. Such lines must be labelled "breaks the 5% daily rule, not for the
    contest". Never call this in a trading run."""
    global GUARD
    GUARD = GuardLimits(stop_pct=1.0)
STRATEGY = StrategyParams()
BACKTEST = BacktestParams()
IMPROVE = ImproveLimits()
