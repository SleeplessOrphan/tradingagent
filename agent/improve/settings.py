"""Which AI does which job in the self-improvement loop.

Defaults (agreed with Kirsten):
    planner   = Google Gemini   reads the log, scores and past attempts; proposes one small improvement
    coder     = Anthropic Claude builds the challenger model
    adversary = OpenAI          tries to break it (look-ahead, overfitting, protected-file edits)

Everything here can be overridden with environment variables (GitHub repo variables in CI):
    IMPROVE_ROLES="planner=google,coder=anthropic,adversary=openai"
    IMPROVE_ROTATE=1                      rotate the three vendors through the three roles, one step per attempt
    IMPROVE_TIER=cheap|mid|strong         force a model tier (default: steps up every 24 h, see TIERS)
    IMPROVE_MODEL_ANTHROPIC=...           model id per vendor (overrides the tier)
    IMPROVE_MODEL_OPENAI=...
    IMPROVE_MODEL_GOOGLE=...
    IMPROVE_PRICE_OPENAI="8,40"           USD per 1M input,output tokens (used for the spending cap)

The spending cap, gate rules and live-switch limit are in agent/config.py.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

ROLES = ("planner", "coder", "adversary")
VENDORS = ("google", "anthropic", "openai")

DEFAULT_ROLES = {"planner": "google", "coder": "anthropic", "adversary": "openai"}

# Model tiers. The loop starts on "cheap" and steps up one tier every IMPROVE.tier_hours (24 h), or
# sooner once a tier has used its share of the remaining budget, until the $25 total is used.
# Checked against the vendors' pricing pages on 2026-11-28.
TIERS: list[tuple[str, dict[str, str]]] = [
    ("cheap", {"google": "gemini-3.8-flash", "anthropic": "claude-haiku-5-5", "openai": "gpt-6-luna"}),
    ("mid", {"google": "gemini-4-neon", "anthropic": "claude-sonnet-5-5", "openai": "gpt-6.2-sol"}),
    ("strong", {"google": "gemini-4-argon", "anthropic": "claude-opus-5-5", "openai": "gpt-6.2-astra"}),
]
TIER_NAMES = [t[0] for t in TIERS]
DEFAULT_MODELS = dict(TIERS[0][1])

# USD per 1M tokens (input, output), standard API rates. Used to enforce the budget, so where a price
# is unconfirmed it errs high. Entries: list of (valid_until or None, input, output, long_prompt_rule).
# long_prompt_rule = (prompt tokens above which, input, output) or None.
MODEL_PRICES: dict[str, list[tuple]] = {
    "claude-haiku-5-5": [(None, 0.10, 0.50, (100_000, 0.50, 2.50))],
    "claude-sonnet-5-5": [(None, 2.0, 10.0, None)],
    "claude-opus-5-5": [(None, 4.0, 20.0, None)],
    # gpt-6-luna: only batch/flex rates ($0.05/$0.25) are listed; standard assumed 4x higher
    "gpt-6-luna": [(None, 0.20, 1.00, None)],
    "gpt-6.2-sol": [(None, 2.0, 10.0, None)],
    "gpt-6.2-astra": [(None, 8.0, 40.0, None)],
    # Gemini bills thinking tokens as output
    "gemini-3.8-flash": [("2026-12-31", 0.75, 3.75, None), (None, 1.50, 7.50, None)],
    # gemini-3.1-pro-preview answers only on Google's beta API, so every mid-tier planner call failed (29 Nov).
    # Kirsten asked for a model released in the last couple of weeks: Gemini 4 Neon (18 Nov 2026), $3/$15.
    "gemini-4-neon": [(None, 3.0, 15.0, None)],
    "gemini-3.1-pro-preview": [(None, 2.0, 12.0, (200_000, 4.0, 18.0))],
    "gemini-4-argon": [("2026-11-30", 2.0, 10.0, None), (None, 4.0, 20.0, None)],
}
UNKNOWN_PRICE = (10.0, 50.0)   # any other model: assume expensive

API_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GEMINI_API_KEY",
}

# judge = each account 2 advisor (and each account 3 debater); judge_chair = Claude deciding between the two
# advisors; judge_review = the weekly self-review. Stronger models think before answering, hence the room.
MAX_OUTPUT_TOKENS = {"planner": 8000, "coder": 32000, "adversary": 4000, "judge": 4000, "judge_chair": 6000,
                     "judge_review": 8000}

IDEAS_PER_CYCLE = 3      # the planner proposes up to this many ideas per cycle
VARIANTS_PER_IDEA = 3    # the coder writes this many variants of each idea; all are tested


@dataclass(frozen=True)
class RoleAssignment:
    role: str
    vendor: str
    model: str

    @property
    def label(self) -> str:
        return f"{self.vendor}:{self.model}"


def parse_roles(text: str | None) -> dict[str, str]:
    roles = dict(DEFAULT_ROLES)
    for part in (text or "").split(","):
        if "=" not in part:
            continue
        role, vendor = (x.strip().lower() for x in part.split("=", 1))
        if role not in ROLES or vendor not in VENDORS:
            raise ValueError(f"bad IMPROVE_ROLES entry {part!r}")
        roles[role] = vendor
    if roles["coder"] == roles["adversary"]:
        raise ValueError("the coder and the adversary must be different vendors")
    return roles


def rotate(roles: dict[str, str], step: int) -> dict[str, str]:
    """Shift each role to the next vendor in the cycle. Keeps coder != adversary when all differ."""
    order = [roles[r] for r in ROLES]
    if len(set(order)) < len(order):
        return roles
    k = step % len(order)
    shifted = order[k:] + order[:k]
    return dict(zip(ROLES, shifted))


def price_for(vendor: str, model: str | None = None, input_tokens: int = 0,
              day: str | None = None) -> tuple[float, float]:
    """USD per 1M (input, output) tokens for this model on this day (ISO date, default today)."""
    raw = os.environ.get(f"IMPROVE_PRICE_{vendor.upper()}")
    if raw:
        a, b = (float(x) for x in raw.split(","))
        return a, b
    from datetime import date

    day = day or date.today().isoformat()
    for until, pin, pout, long_rule in MODEL_PRICES.get(model or DEFAULT_MODELS[vendor], []):
        if until is None or day <= until:
            if long_rule and input_tokens > long_rule[0]:
                return long_rule[1], long_rule[2]
            return pin, pout
    return UNKNOWN_PRICE


def model_for(vendor: str, tier: str | None = None) -> str:
    """IMPROVE_MODEL_<VENDOR> wins; otherwise the vendor's model in the current tier."""
    models = dict(TIERS)[tier] if tier in TIER_NAMES else DEFAULT_MODELS
    return os.environ.get(f"IMPROVE_MODEL_{vendor.upper()}") or models[vendor]


def assignments(attempt_number: int, env: dict | None = None, tier: str | None = None) -> dict[str, RoleAssignment]:
    env = os.environ if env is None else env
    roles = parse_roles(env.get("IMPROVE_ROLES"))
    if str(env.get("IMPROVE_ROTATE", "")).lower() in ("1", "true", "yes"):
        roles = rotate(roles, attempt_number - 1)
    return {r: RoleAssignment(r, v, model_for(v, tier)) for r, v in roles.items()}
