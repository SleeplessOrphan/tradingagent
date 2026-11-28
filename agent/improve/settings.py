"""Which AI does which job in the self-improvement loop.

Defaults (agreed with Kirsten):
    planner   = Google Gemini   reads the log, scores and past attempts; proposes one small improvement
    coder     = Anthropic Claude builds the challenger model
    adversary = OpenAI          tries to break it (look-ahead, overfitting, protected-file edits)

Everything here can be overridden with environment variables (GitHub repo variables in CI):
    IMPROVE_ROLES="planner=google,coder=anthropic,adversary=openai"
    IMPROVE_ROTATE=1                      rotate the three vendors through the three roles, one step per attempt
    IMPROVE_MODEL_ANTHROPIC=...           model id per vendor
    IMPROVE_MODEL_OPENAI=...
    IMPROVE_MODEL_GOOGLE=...
    IMPROVE_PRICE_OPENAI="8,40"           USD per 1M input,output tokens (used for the spending cap)

The spending cap, gate margin and one-champion-a-day rule are in agent/config.py (protected).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

ROLES = ("planner", "coder", "adversary")
VENDORS = ("google", "anthropic", "openai")

DEFAULT_ROLES = {"planner": "google", "coder": "anthropic", "adversary": "openai"}

# Cheapest current model per vendor (2026-11-28), chosen to fit a $25/month budget.
# The flagships (claude-opus-5-5, gpt-6.2-astra, gemini-4-argon) cost 10-40x more per cycle.
DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
    "google": "gemini-3.8-flash",
}

# USD per 1M tokens (input, output). Used only to enforce the budget, so err on the high side.
# claude-haiku-5-5: list price $0.10/$0.50. gemini-3.8-flash: $0.75/$3.75 until 2026-12-31, then
# $1.50/$7.50 (thinking billed as output); the 2027 rate is used. gpt-6-luna: price not confirmed
# on OpenAI's pricing page (~$0.05/$0.25 reported), so a deliberately high placeholder.
# Override with IMPROVE_PRICE_<VENDOR>="in,out".
DEFAULT_PRICES = {
    "anthropic": (0.10, 0.50),
    "openai": (0.20, 1.00),
    "google": (1.50, 7.50),
}

API_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GEMINI_API_KEY",
}

MAX_OUTPUT_TOKENS = {"planner": 8000, "coder": 32000, "adversary": 4000}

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


def model_for(vendor: str) -> str:
    return os.environ.get(f"IMPROVE_MODEL_{vendor.upper()}") or DEFAULT_MODELS[vendor]


def price_for(vendor: str) -> tuple[float, float]:
    raw = os.environ.get(f"IMPROVE_PRICE_{vendor.upper()}")
    if raw:
        a, b = (float(x) for x in raw.split(","))
        return a, b
    return DEFAULT_PRICES[vendor]


def assignments(attempt_number: int, env: dict | None = None) -> dict[str, RoleAssignment]:
    env = os.environ if env is None else env
    roles = parse_roles(env.get("IMPROVE_ROLES"))
    if str(env.get("IMPROVE_ROTATE", "")).lower() in ("1", "true", "yes"):
        roles = rotate(roles, attempt_number - 1)
    return {r: RoleAssignment(r, v, model_for(v)) for r, v in roles.items()}
