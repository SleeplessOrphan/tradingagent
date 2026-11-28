"""AI trade judge for paper account 2: the champion's trades, each checked by a cheap AI model first.

Account 1 trades the plain champion. Account 2 trades the same champion, but before each new trade a
cheap model (Gemini Flash by default, Claude Haiku as a fallback) reads a short briefing: the forecast
and its confidence, recent prices, the option prices and implied volatility, upcoming market events and
earnings, and recent news headlines (Alpaca's free news feed). It answers in fixed JSON:
up / down / skip, a confidence, a size from 0 to 1.5 and a one-line reason.

Code decides, not the AI:
  - "skip", or a direction that disagrees with the champion's trade -> no trade;
  - otherwise the trade's normal risk is multiplied by the size (0..1.5); the contest limits
    (5% at risk per trade, total risk, daily loss stop) still apply afterwards;
  - any error, unreadable reply or a budget that would be exceeded -> no trade.
Every call is logged with its reason and cost in logs/account2/judgements.csv, and the cost counts
against the same all-time AI budget as the improvement loop.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date

import numpy as np

from . import log
from .config import IMPROVE

SYSTEM = """You are a careful options-trading risk reviewer in a paper-trading contest scored on profit first,
then small drawdowns. A statistical model has proposed one trade. You get a short briefing with the model's
forecast, recent prices, the option prices, implied volatility, upcoming scheduled events and recent news.
Decide whether the trade should go ahead. Skip when news or an event (earnings, Fed, CPI, jobs report) makes
the move a coin toss or the risk lopsided, when the option prices look poor value for the move needed, or when
the news clearly contradicts the forecast. Trade bigger (size above 1) only with clear supporting evidence.
"second_opinion_kronos", when present, is an independent pre-trained price-pattern model (Kronos) that sampled
many possible price paths: its chance_up and expected_return over the horizon, and its live record so far next to
the model's. Weigh it with everything else: agreement supports the trade, a strong disagreement is a reason for
caution, but neither model is reliable on its own, so trust whichever has the better live record more.
"market_playbook", when present, shows today's market readings and how the strategy did against simply holding
the S&P 500 in past months with similar readings, and which style did best then. It is fitted on a short past
(see its caveat): use it as mild advice on size, never as a reason on its own.
Reply with ONE JSON object and nothing else:
{"decision": "up" | "down" | "skip", "confidence": 0.0-1.0, "size": 0.0-1.5, "reason": "<= 25 words"}
"decision" is the direction you expect over the trade's horizon ("skip" = do not trade)."""

MAX_SIZE = 1.5


def assignment():
    """Cheap model: Gemini Flash if its key is set, else Claude Haiku (JUDGE_VENDOR / JUDGE_MODEL override)."""
    from .improve.settings import API_KEY_ENV, RoleAssignment, model_for

    vendor = os.getenv("JUDGE_VENDOR")
    if not vendor:
        vendor = next((v for v in ("google", "anthropic", "openai") if os.getenv(API_KEY_ENV[v])), "google")
    return RoleAssignment("judge", vendor, os.getenv("JUDGE_MODEL") or model_for(vendor, "cheap"))


def parse(text: str) -> dict:
    """Validate the reply. Raises ValueError if it is not the fixed format."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    d = json.loads(m.group(0))
    decision = str(d.get("decision", "")).strip().lower()
    if decision not in ("up", "down", "skip"):
        raise ValueError(f"decision {decision!r} is not up/down/skip")
    conf, size = float(d.get("confidence", 0)), float(d.get("size", 0))
    if not (np.isfinite(conf) and np.isfinite(size)):
        raise ValueError("confidence/size not numbers")
    return {"decision": decision, "confidence": min(max(conf, 0.0), 1.0), "size": min(max(size, 0.0), MAX_SIZE),
            "reason": str(d.get("reason", ""))[:300]}


def multiplier(verdict: dict, bullish: bool) -> float:
    """How much of the normal risk to take: 0 = no trade."""
    if verdict["decision"] == "skip" or (verdict["decision"] == "up") != bullish:
        return 0.0
    return verdict["size"]


def price_summary(df) -> dict:
    """Recent price action from daily bars (only data up to today)."""
    if df is None or len(df) < 21:
        return {}
    c = df["close"].astype(float)
    r = c.pct_change()
    return {"last_close": round(float(c.iloc[-1]), 2),
            "return_1d_pct": round(float(c.iloc[-1] / c.iloc[-2] - 1) * 100, 2),
            "return_5d_pct": round(float(c.iloc[-1] / c.iloc[-6] - 1) * 100, 2),
            "return_20d_pct": round(float(c.iloc[-1] / c.iloc[-21] - 1) * 100, 2),
            "realised_vol_20d_annual_pct": round(float(r.iloc[-20:].std() * np.sqrt(252)) * 100, 1),
            "distance_from_50d_high_pct": round(float(c.iloc[-1] / c.iloc[-50:].max() - 1) * 100, 2)}


def events_for(symbol: str, today: date | None = None) -> dict:
    from .events import CAP, earnings_dates, holidays, upcoming

    out = {"market_events": upcoming(today)}
    try:
        e = earnings_dates(symbol, allow_download=False)
        t = np.datetime64(today or date.today(), "D")
        nxt = e[e >= t]
        if len(nxt):
            days = int(np.busday_count(t, nxt[0], holidays=holidays()))
            out["next_earnings"] = str(nxt[0]) if days <= CAP else "not within 30 trading days"
    except Exception:
        pass
    return out


def briefing(fc, idea, quote, spot: float, prices: dict | None, broker=None, params=None) -> str:
    b: dict = {
        "symbol": fc.symbol,
        "model_forecast": {"chance_up": round(float(fc.p_up), 3), "horizon_trading_days": getattr(params, "horizon_days", None),
                           "direction": "up" if fc.p_up >= 0.5 else "down"},
        "proposed_trade": {"structure": idea.structure, "option_type": idea.kind,
                           "bullish": bool(idea.bullish), "spot": round(float(spot), 2),
                           "long_strike": quote.long_strike, "short_strike": quote.short_strike or None,
                           "expiry": str(quote.expiry), "price_per_share": round(float(quote.limit_price()), 2),
                           "planned_hold_trading_days": getattr(params, "hold_days", None)},
        "recent_prices": price_summary((prices or {}).get(fc.symbol)),
        "events": events_for(fc.symbol),
    }
    try:
        from .playbook import for_judge
        pb = for_judge()
        if pb and pb.get("matching_entries"):
            b["market_playbook"] = pb
    except Exception:  # informational only
        pass
    try:
        from .kronos_view import today_view
        k = today_view(fc.symbol)
        if k:
            b["second_opinion_kronos"] = k
    except Exception:  # informational only
        pass
    if broker is not None:
        for name, fn in (("implied_volatility", "implied_vol"), ("news", "news")):
            try:
                v = getattr(broker, fn)(quote.long_symbol if name == "implied_volatility" else fc.symbol)
                if v:
                    b[name] = v
            except Exception:
                pass
    return json.dumps(b, default=str)


def review(fc, idea, quote, spot: float, prices: dict | None = None, broker=None, params=None, llm=None) -> tuple[float, str]:
    """(risk multiplier 0..1.5, reason). Never raises: any failure means no trade."""
    from .improve.history import Paths, budget_status
    from .improve.llm import LLM, worst_case_cost

    a = assignment()
    row = {"symbol": fc.symbol, "p_up": round(float(fc.p_up), 4), "structure": idea.structure,
           "bullish": idea.bullish, "vendor": a.vendor, "model": a.model, "cost_usd": 0.0}
    try:
        prompt = briefing(fc, idea, quote, spot, prices, broker, params)
        paths = Paths()
        bs = budget_status(IMPROVE.monthly_ai_budget_usd, IMPROVE.total_ai_budget_usd, paths)
        worst = worst_case_cost(a, SYSTEM, prompt) + IMPROVE.budget_reserve_usd
        if not bs["ok"] or bs["spent_total"] + worst > IMPROVE.total_ai_budget_usd \
                or bs["spent_month"] + worst > IMPROVE.monthly_ai_budget_usd:
            raise RuntimeError("AI budget used up, so no judged trades")
        reply = (llm or LLM()).ask(a, SYSTEM, prompt)
        row.update(cost_usd=reply.cost_usd, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
        v = parse(reply.text)
        mult = multiplier(v, idea.bullish)
        row.update(decision=v["decision"], confidence=v["confidence"], size=v["size"], multiplier=mult,
                   reason=v["reason"])
        log.append("judgements", row)
        return mult, v["reason"]
    except Exception as e:  # no trade on any failure
        billed = getattr(e, "charged", None)   # a refused or cut-off reply is still billed
        if billed is not None:
            row.update(cost_usd=billed.cost_usd, input_tokens=billed.input_tokens, output_tokens=billed.output_tokens)
        row.update(decision="error", multiplier=0.0, reason=f"{type(e).__name__}: {e}"[:300])
        log.append("judgements", row)
        return 0.0, f"AI check failed ({type(e).__name__}), so no trade"
