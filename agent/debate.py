"""AI debate club (paper account 3, live only): three cheap AIs argue each proposed trade.

Each AI gets the same briefing as the account 2 judge (the champion's forecast, the Kronos second opinion,
recent prices, option prices, implied volatility, events and news), but plays a different role:
  quant     numbers first: the forecast, Kronos, momentum, volatility, option value
  macro     the bigger picture: Fed / CPI / jobs, rates, the dollar, market fear, sector mood
  sceptic   looks for reasons the trade fails: crowded moves, news risk, poor option value
The trade goes ahead only if at least 2 of the 3 agree with its direction; 3 of 3 sizes it up (x1.25).
Any failure counts as a "no" vote. Each call is a cheap model (a different vendor per role where keys
exist) and its cost is counted in the all-time AI budget, like the account 2 judge.
Not backtestable: the AIs know what happened after their training dates.
"""
from __future__ import annotations

import os

from . import log
from .config import IMPROVE

ROLES = {
    "quant": "You are a quantitative trader. Judge the trade on the numbers: the model's forecast, the Kronos "
             "second opinion and its live record, momentum, volatility and whether the option price is good value.",
    "macro": "You are a macro strategist. Judge the trade on the bigger picture: scheduled Fed, CPI and jobs "
             "events, rates, the dollar, market fear (VIX) and the mood of the sector.",
    "sceptic": "You are a sceptical, experienced options trader whose job is to find reasons this trade will "
               "fail: crowded moves, news or earnings risk, poor option value, a forecast that contradicts the tape.",
}
COMMON = """You are one of three reviewers in a paper-trading options contest scored on profit first, then small
drawdowns. A statistical model has proposed one trade; you get a short JSON briefing. Vote on it from your role.
Reply with ONE JSON object and nothing else:
{"decision": "up" | "down" | "skip", "confidence": 0.0-1.0, "size": 0.0-1.5, "reason": "<= 25 words"}
"decision" is the direction you expect over the trade's horizon ("skip" = do not trade)."""
VENDOR_ORDER = {"quant": ("google", "anthropic", "openai"), "macro": ("anthropic", "openai", "google"),
                "sceptic": ("openai", "google", "anthropic")}
ALL_AGREE_SIZE = 1.25


def assignment(role: str):
    from .improve.settings import API_KEY_ENV, RoleAssignment, model_for

    vendor = next((v for v in VENDOR_ORDER[role] if os.getenv(API_KEY_ENV[v])), VENDOR_ORDER[role][0])
    return RoleAssignment("judge", vendor, model_for(vendor, "cheap"))   # "judge" sets the token limits


def votes_to_multiplier(votes: list[bool]) -> float:
    n = sum(votes)
    return 0.0 if n < 2 else (ALL_AGREE_SIZE if n == 3 else 1.0)


def review(fc, idea, quote, spot: float, prices=None, broker=None, params=None, llm=None) -> tuple[float, str]:
    """(risk multiplier, reason). Never raises: a failed vote counts as "no"."""
    from .improve.history import Paths, budget_status
    from .improve.llm import LLM, worst_case_cost
    from .judge import briefing, parse

    try:
        prompt = briefing(fc, idea, quote, spot, prices, broker, params)
    except Exception as e:
        return 0.0, f"briefing failed ({type(e).__name__}), so no trade"
    llm = llm or LLM()
    want = "up" if idea.bullish else "down"
    votes, reasons = [], []
    for role, persona in ROLES.items():
        a = assignment(role)
        system = persona + "\n" + COMMON
        row = {"symbol": fc.symbol, "p_up": round(float(fc.p_up), 4), "structure": idea.structure,
               "bullish": idea.bullish, "vendor": a.vendor, "model": a.model, "cost_usd": 0.0, "persona": role}
        try:
            bs = budget_status(IMPROVE.monthly_ai_budget_usd, IMPROVE.total_ai_budget_usd, Paths())
            worst = worst_case_cost(a, system, prompt) + IMPROVE.budget_reserve_usd
            if not bs["ok"] or bs["spent_total"] + worst > IMPROVE.total_ai_budget_usd \
                    or bs["spent_month"] + worst > IMPROVE.monthly_ai_budget_usd:
                raise RuntimeError("AI budget used up")
            reply = llm.ask(a, system, prompt)
            row.update(cost_usd=reply.cost_usd, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
            v = parse(reply.text)
            yes = v["decision"] == want and v["size"] > 0
            row.update(decision=v["decision"], confidence=v["confidence"], size=v["size"],
                       multiplier=1.0 if yes else 0.0, reason=v["reason"])
            reasons.append(f"{role}: {v['decision']} ({v['reason']})")
        except Exception as e:
            yes = False
            billed = getattr(e, "charged", None)   # a refused or cut-off reply is still billed
            if billed is not None:
                row.update(cost_usd=billed.cost_usd, input_tokens=billed.input_tokens, output_tokens=billed.output_tokens)
            row.update(decision="error", multiplier=0.0, reason=f"{type(e).__name__}: {e}"[:300])
            reasons.append(f"{role}: no vote ({type(e).__name__})")
        votes.append(yes)
        log.append("judgements", row)
    mult = votes_to_multiplier(votes)
    return mult, f"{sum(votes)} of 3 agreed. " + " | ".join(reasons)
