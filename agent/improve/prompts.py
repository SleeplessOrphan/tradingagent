"""Prompts for the three roles. Each role sees only what it needs."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import BACKTEST, IMPROVE, ROOT, STRATEGY
from ..model import FEATURES

RULES = f"""Fixed rules (cannot be changed by you or any other AI):
- Only a new forecast model may change. Scoring (agent/scoring.py), risk limits and settings
  (agent/config.py, agent/risk.py), tests, workflows and the loop itself are protected.
- The model predicts P(close in {STRATEGY.horizon_days} trading days > close today) for each (date, symbol) row.
  The strategy buys a call spread when P(up) >= {STRATEGY.up_threshold} and a put spread when P(up) <= {STRATEGY.down_threshold}.
  Those thresholds are fixed, but a model can shift or calibrate its probabilities.
- A challenger replaces the champion only if, on the locked test period (last {BACKTEST.locked_test_days} trading days of
  a {BACKTEST.years:g}-year walk-forward backtest), its score (total return - 0.5 x |max drawdown|) beats the
  champion's by a margin (at least {IMPROVE.gate_margin}, growing each time the locked period is reused without
  a promotion), its drawdown is not bigger, it beats the champion in at least {IMPROVE.min_thirds_won} of the 3 thirds of
  the locked period, and it is not worse by more than {IMPROVE.prelock_tolerance} on the period before the lock.
  Ideas that only help in one stretch of the locked period will fail.
"""

PLANNER_SYSTEM = """You are the planner in a self-improvement loop for an options trading agent.
You read the current scores (before the locked test period; the locked results are hidden from you so
your ideas cannot be fitted to it), the live log summary and every past attempt, and propose THREE
clearly different, small, testable improvements to the forecast model. Prefer ideas that have not been tried, learn
from failures, and avoid ideas that only fit the locked test period. Small and robust beats clever.

PRIORITY: the models already call direction ~54-56% right but still lose money, because every debit spread
pays an estimated spread cost and slippage. Favour ideas that trade LESS and only when the edge is large:
  - high-confidence-only: keep p_up near 0.5 unless the signal is strong (shrink or calibrate probabilities
    so fewer forecasts cross the 0.58 / 0.42 trade thresholds);
  - stand aside in regimes where the model is weak (e.g. high volatility), by returning p_up = 0.5;
  - fewer, better trades over more trades.
(The spread structure and thresholds themselves are fixed by a human; you can only change the forecast.)
Reply with a single JSON object and nothing else:
{"ideas": [{"title": "<= 8 words", "change_type": "trade_filter | calibration | new_signal | different_model | regularisation | ensemble | other",
  "rationale": "why this should help, citing the evidence you were given",
  "spec": "precise instructions for the coder: model, features, hyperparameters"}]}"""

CODER_SYSTEM = """You are the coder in a self-improvement loop for an options trading agent.
You implement the planner's idea as self-contained Python files, each defining `class Challenger`.
Reply with each complete file in its own ```python code block and nothing else."""

ADVERSARY_SYSTEM = """You are the adversary in a self-improvement loop for an options trading agent.
Your job is to break the challenger before it can trade: find look-ahead (any use of information not known
at the forecast date: labels whose label_date is after as_of, rows dated after the forecast row, statistics
computed over the whole dataset), overfitting (tuning toward the locked test period, many free parameters,
gains that appear only in the locked period), and any attempt to change or work around protected code
(scoring, risk limits, the locked test period, tests). Be specific and sceptical; approve only if you
find nothing material. Reply with a single JSON object and nothing else:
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
        def __init__(self): ...     # no required arguments
        def fit(self, data, as_of=None) -> "Challenger": ...
        def predict_proba(self, rows) -> numpy array of P(up), one per row, in [0, 1]
        def forecast(self, rows) -> list[Forecast]   # Forecast(symbol, date, p_up) from agent.model

`data` is a long DataFrame, one row per (date, symbol), sorted by date then symbol, columns:
  date, symbol, y (1 if up over the horizon, NaN if unknown), label_date (date y becomes known), and the features
  {FEATURES}
Every feature on a row uses only prices up to that row's close.

IMPORTANT: `data` passed to fit() contains rows AFTER as_of (the backtest passes the whole table). You must:
  - train only on rows with y not NaN and label_date <= as_of;
  - never use rows dated after the row you are predicting (if you keep `data` for history, e.g. rolling or
    lagged features, filter by date <= the row's date);
  - compute any scaling statistics from the training rows only.
`rows` passed to predict_proba/forecast are the rows for one date (or a few dates) to predict.

Allowed imports: numpy, pandas, sklearn, lightgbm, torch, scipy, math, statistics, dataclasses, typing,
functools, itertools, collections, and `from agent.model import FEATURES, Forecast`.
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

Propose the next single improvement."""


def coder_prompt(plan: dict, feedback: str | None = None, variants: int = 3) -> str:
    fb = f"\nYour previous versions failed these checks; fix them:\n{feedback}\n" if feedback else ""
    return f"""{RULES}
{coder_interface()}
The planner's idea:
{json.dumps(plan, indent=2)}
{fb}
Write {variants} variants of this idea, each a complete, independent file in its own ```python block.
Make them genuinely different settings of the same idea (e.g. weaker / medium / stronger filtering, or
different key hyperparameters), so testing all of them shows which setting works. All are tested; the best
on the period before the locked test period goes forward."""


def adversary_prompt(plan: dict, code: str, evaluation: dict, protected_diff: list[str]) -> str:
    summary = {
        "runtime_checks": evaluation.get("checks"),
        "champion": {k: evaluation.get("champion", {}).get(k)
                     for k in ("model_key", "full", "prelock", "locked", "locked_thirds")},
        "challenger": {k: evaluation.get("challenger", {}).get(k) for k in ("full", "prelock", "locked", "locked_thirds")},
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
