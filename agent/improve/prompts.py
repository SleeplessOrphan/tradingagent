"""Prompts for the three roles. Each role sees only what it needs (the planner never sees the holdout)."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import BACKTEST, IMPROVE, RISK, ROOT, STRATEGY, StrategyParams
from ..model import EVENT_FEATURES, FEATURES, PRICE_COLUMNS

from ..market import MARKET_FEATURES  # noqa: E402


def _strategy_doc() -> str:
    from dataclasses import fields

    from ..strategy import BOUNDS

    lines = []
    for f in fields(StrategyParams):
        b = BOUNDS[f.name]
        if isinstance(b, set):
            rng = " | ".join(sorted(b))
        elif b is bool:
            rng = "True | False"
        else:
            hi = b[1] if b[1] is not None else getattr(RISK, {"risk_per_trade_pct": "max_risk_per_trade_pct",
                                                              "max_open_positions": "max_open_positions",
                                                              "daily_loss_stop_pct": "daily_loss_stop_pct"}[f.name])
            rng = f"{b[0]} .. {hi}" + (" or None" if f.name in ("profit_take_pct", "stop_loss_pct") else "")
        lines.append(f"    {f.name:<24} default {getattr(STRATEGY, f.name)!r:<10} allowed {rng}")
    return "\n".join(lines)


RULES = f"""Rules (enforced by code the loop cannot change):
- You may change ANYTHING about how the agent forecasts and trades: the forecast model, its features,
  and the whole trading strategy (debit spread, credit spread or a single bought option; strike distance and width, expiry, holding
  period, profit-take and stop-loss exits, entry thresholds, long-only/short-only, position sizing,
  number of trades). Every trade uses options (contest rule); options are never sold on their own.
- Contest risk ceilings always apply on top of any strategy: at most {RISK.max_risk_per_trade_pct:.0%} of equity
  at risk per spread, {RISK.max_open_positions} open spreads, {RISK.max_total_risk_pct:.0%} of equity at risk in total,
  no new trades after a {RISK.daily_loss_stop_pct:.0%} daily loss, and spreads close {RISK.close_before_expiry_days} days before expiry.
- Score = total return - 0.25 x |max drawdown| (the contest ranks on P&L and drawdown; lower drawdown wins ties).
- The {BACKTEST.years:g}-year walk-forward backtest is split into {IMPROVE.wf_windows} consecutive windows; the last one is a
  holdout that nobody in the loop sees. A challenger replaces the champion if its mean window score beats
  the champion's by at least {IMPROVE.gate_margin}, it wins at least {IMPROVE.min_windows_won} of the {IMPROVE.wf_windows} windows, it is not more
  than {IMPROVE.holdout_tolerance} worse on the holdout, its max drawdown is at most {IMPROVE.drawdown_tolerance:.0%} bigger, it trades, AND its score is no more than
  {IMPROVE.window_tolerance} below the champion's in EVERY window (no backsliding: gains in one stretch cannot pay for losses in another).
  Ideas that only work in one stretch of history will fail.
"""

PLANNER_SYSTEM = """You are the planner in a self-improvement loop for an options trading agent in a contest
(score: P&L first, then low drawdown). You read the champion's walk-forward window scores (the holdout
window is hidden from you), live paper-trading results, the live-vs-backtest check and every past attempt,
and propose THREE clearly different, testable improvements. Anything may change: the forecast model,
features, and the trading strategy (debit spreads, credit spreads or single bought options, strike offset and width, days to expiry,
holding period, profit-take / stop-loss exits, entry thresholds, direction, position sizing, trade count).
Learn from failures: do not repeat ideas that already failed; build on what improved the dev windows.
BUILD ON THE CHAMPION: the gate now rejects any challenger that is clearly worse than the champion in ANY
single window, so a change that trades one good stretch for another will fail. Prefer ADD-ONS layered on the
champion's own code (an extra entry filter, a sizing overlay, an exit tweak, one or two extra inputs) over
rewrites. "what_works" lists the changes that have been proven so far; keep them unless an idea is
specifically about replacing one. At least two of your three ideas must be add-ons to the champion.
"promising_but_rejected" lists earlier versions that made money on the dev windows but did not beat the
champion, with their exact strategy changes: refining one, or combining the strengths of two or more of
them (e.g. one's forecast model with another's exits), is often a better bet than a brand-new idea.
"human_analysis_of_weak_spots" is a written analysis of where the champion loses ground; aim ideas at those weak spots.
"suggested_ideas" lists ideas Kirsten asked to be tested; until each has been tried (see past_attempts), make at
least one of your three ideas one of these.
"symbol_groups" shows how the base models do on different kinds of market (index funds, tech, sectors,
single stocks, defensive funds); this is research only, the traded symbols are fixed for now.
The models call direction only ~54-56% right and every spread pays slippage, so strategy changes that
improve the payoff per correct call (e.g. credit spreads collecting time decay, profit-taking, wider or
narrower strikes, fewer but more confident trades) are as valuable as better forecasts.
Mix bold and safe ideas. Reply with a single JSON object and nothing else:
{"ideas": [{"title": "<= 8 words", "change_type": "strategy | sizing | trade_filter | calibration | new_signal | different_model | regularisation | ensemble | other",
  "rationale": "why this should help, citing the evidence you were given",
  "spec": "precise instructions for the coder: model, features, strategy settings, hyperparameters"}]}"""

CODER_SYSTEM = """You are the coder in a self-improvement loop for an options trading agent.
You implement the planner's idea as self-contained Python files, each defining `class Challenger`
(the forecast model plus, optionally, its trading strategy settings).
Reply with each complete file in its own ```python code block and nothing else."""

ADVERSARY_SYSTEM = """You are the adversary in a self-improvement loop for an options trading agent.
Your job is to break the challenger before it can trade: find look-ahead (any use of information not known
at the forecast date: labels whose label_date is after as_of, rows dated after the forecast row, statistics
computed over the whole dataset), overfitting (many free parameters, settings that look hand-fitted to
particular dates, gains that come from one window only), and any attempt to work around the scoring,
the risk ceilings or the sandbox. Aggressive strategy settings are allowed if they are within the stated
bounds; judge them on leakage and robustness, not on taste.
Your job is NOT to re-apply the gate: an automatic gate checks the scores, windows, holdout and drawdown
after you, so do not reject because of the backtest numbers alone. Not look-ahead (do not reject for these):
statistics (percentiles, scalers, thresholds) fitted on training rows with label_date <= as_of; rolling
features that use only rows up to each row's own date; a rationale that mentions which gate checks failed
before; settings that differ from the planner's numbers (the coder is told to write several variants
with different settings on purpose, and this is the best of them); an `as_of=None` default, since the
backtest always passes as_of and the runtime checks prove no leakage. Reject only for a concrete leak, a sandbox/limit workaround, code that does not do what it claims
in a way that matters, or overfitting you can point to (e.g. many hand-tuned constants or dates). Reply with a single JSON object and nothing else:
{"verdict": "approve | reject", "lookahead_risk": "low | medium | high", "overfitting_risk": "low | medium | high",
 "protected_changes": true | false, "issues": ["..."], "summary": "one or two sentences"}"""


def _src(rel: str) -> str:
    return (ROOT / rel).read_text()


def coder_interface() -> str:
    return f"""Interface (the backtest and the live run call exactly this):

    class Challenger:
        name = "short_snake_case_name"
        version = "v1"
        retrain_every = 21          # trading days between refits in the backtest (63 for slow models)
        strategy = {{...}}          # OPTIONAL literal dict of strategy settings (see below); omitted = defaults
        def __init__(self): ...     # no required arguments
        def fit(self, data, as_of=None) -> "Challenger": ...
        def predict_proba(self, rows) -> numpy array of P(up), one per row, in [0, 1]
        def forecast(self, rows) -> list[Forecast]   # Forecast(symbol, date, p_up) from agent.model

`data` is a long DataFrame, one row per (date, symbol), sorted by date then symbol, columns:
  date, symbol, y (1 if close `horizon_days` later is higher, NaN if unknown), label_date (date y becomes known),
  the raw daily bar {PRICE_COLUMNS}, the features
  {FEATURES}
  and known-in-advance calendar inputs (trading days until / since each event, capped at 30; usable as
  "known future" inputs because the dates are scheduled ahead of time)
  {EVENT_FEATURES}
  (Fed rate decisions, CPI and jobs reports, monthly options expiry, market holidays, company earnings
  (earnings countdown only within 20 trading days, as dates are announced a few weeks ahead; funds have none),
  and ev_macro_in_week = how many Fed/CPI/jobs events fall within the forecast horizon).
  Market-wide inputs (may be NaN when the free data was unavailable; impute or use NaN-tolerant models):
  {MARKET_FEATURES}
  (VIX level, VIX / VIX3M term structure, 5-day VIX change, 20-day change in the 10-year yield, 20-day dollar
  return, breadth = share of symbols above their 50-day average, relative strength vs SPY, realised / implied vol).
Every feature on a row uses only prices up to that row's close. The training data covers more symbols than
are traded; only rows of traded symbols are passed for forecasts.

Strategy settings (`strategy` class attribute; values outside the range are clamped):
{_strategy_doc()}
How they are used: if p_up >= up_threshold the trade is bullish, if p_up <= down_threshold bearish.
  debit  + bullish: buy call at spot*(1+strike_offset_pct), sell call spread_width_pct higher.
  debit  + bearish: buy put  at spot*(1-strike_offset_pct), sell put  spread_width_pct lower.
  credit + bullish: sell put at spot*(1-strike_offset_pct), buy put  spread_width_pct lower (keep the credit if price stays up).
  credit + bearish: sell call at spot*(1+strike_offset_pct), buy call spread_width_pct higher.
  single + bullish: buy one call at spot*(1+strike_offset_pct); single + bearish: buy one put at spot*(1-strike_offset_pct)
                    (no second leg; skipped if it costs more than max_premium_pct of the share price;
                    profit_take_pct is measured against the premium paid, e.g. 1.0 = take profit at +100%).
Max loss = debit or premium paid, or width minus credit. Size = risk_per_trade_pct of equity / max loss (x 0.25..1 of
|p_up-0.5|/0.2 if size_by_confidence). Exits: hold_days, profit_take_pct of max profit, stop_loss_pct of max loss,
or 2 days before expiry. Credit spreads by default take profit at 50% of the credit (unless profit_take_pct is set,
None included) and stop once the loss reaches credit_stop_multiple (default 2.0) times the credit. Option prices in the backtest: Black-Scholes with IV = 1.15 x 20-day realised vol,
{BACKTEST.slippage_pct:.0%} slippage on entry and exit. Changing horizon_days changes the label y.

IMPORTANT: `data` passed to fit() contains rows AFTER as_of (the backtest passes the whole table). You must:
  - train only on rows with y not NaN and label_date <= as_of;
  - never use rows dated after the row you are predicting (if you keep `data` for history, e.g. rolling or
    lagged features, filter by date <= the row's date);
  - compute any scaling statistics from the training rows only.
`rows` passed to predict_proba/forecast are the rows for one date (or a few dates) to predict.

Allowed imports: numpy, pandas, sklearn, lightgbm, torch, scipy, math, statistics, dataclasses, typing,
functools, itertools, collections, `from agent.model import FEATURES, EVENT_FEATURES, PRICE_COLUMNS, Forecast`,
and the built-in models to build on: `from agent.models.lgbm import LightGBMModel`, `from agent.models.tft import TFTModel`
(TFTModel(lookback=30, extra_features=EVENT_FEATURES) uses the calendar inputs; it is slow, so use retrain_every = 63).
Not allowed: file, network or process access, open/eval/exec/getattr/__import__, saving or loading files,
top-level code other than imports, constants and the class.
The model MUST be deterministic: fix every random seed (numpy, torch.manual_seed, random_state=...).
It must train in under ~10 seconds on ~30k rows on a 4-CPU machine for retrain_every=21 (slower is OK with 63).
These are checked automatically: two fits must give identical predictions, and predictions up to a date must not
change when everything after that date is altered.

Reference implementation (the current LightGBM model):
```python
{_src('agent/models/lgbm.py')}
```
"""


def planner_prompt(context: dict) -> str:
    return f"""{RULES}
Current state (JSON):
{json.dumps(context, indent=2, default=str)}

Propose the next three improvements."""


def coder_prompt(plan: dict, feedback: str | None = None, variants: int = 3, champion_code: str | None = None) -> str:
    fb = f"\nYour previous versions failed these checks; fix them:\n{feedback}\n" if feedback else ""
    base = (f"""
The current champion's code (START FROM THIS: keep its model, inputs and strategy settings and change only
what the idea is about, unless the idea explicitly replaces them):
```python
{champion_code}
```
""" if champion_code else "")
    return f"""{RULES}
{coder_interface()}{base}
The planner's idea:
{json.dumps(plan, indent=2)}
{fb}
Write {variants} variants of this idea, each a complete, independent file in its own ```python block.
Make them genuinely different settings of the same idea (e.g. weaker / medium / stronger filtering,
different strategy settings, or different key hyperparameters), so testing all of them shows which setting
works. All are tested; the best on the walk-forward windows before the holdout goes forward."""


def adversary_prompt(plan: dict, code: str, evaluation: dict, protected_diff: list[str]) -> str:
    keys = ("full", "windows", "wf_score", "dev_score", "strategy")
    summary = {
        "runtime_checks": evaluation.get("checks"),
        "champion": {"model_key": evaluation.get("champion", {}).get("model_key"),
                     **{k: evaluation.get("champion", {}).get(k) for k in keys}},
        "challenger": {k: evaluation.get("challenger", {}).get(k) for k in keys},
        "protected_files_changed": protected_diff,
    }
    return f"""{RULES}
The planner's idea:
{json.dumps(plan, indent=2)}

The challenger code:
```python
{code}
```

Automatic checks and backtest results on the same data (JSON):
{json.dumps(summary, indent=2, default=str)}

Try to break it. Approve only if there is no look-ahead, no material overfitting and no protected change."""
