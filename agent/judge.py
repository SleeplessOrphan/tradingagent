"""AI Judge for paper account 2: a panel that resizes account 1's planned trades (design agreed 28 Nov 2026).

Mission: make each v8 trade more profitable on average by sizing it to the evidence. It changes only the
SIZE of a trade account 1 already planned (agent/plan.py): 0 = skip, 1 = normal, up to 1.5. It never picks
the stock, direction, option or exit.

The panel (each model can be overridden by repo variables JUDGE_ADVISORS / JUDGE_CHAIR):
  advisors  Google Gemini 4 Argon and OpenAI GPT-6.2 Sol. Each reads the same briefing on its own (the
            forecast, recent prices, the option price and implied volatility, events and earnings, Alpaca
            news with summaries, the market playbook, market mood and the Judge's own track record and
            lessons) and answers in fixed JSON with a size, its evidence and about 100 words of reasoning.
  chair     Claude Sonnet 5.5 reads the briefing and both answers, labelled only "Advisor A" / "Advisor B"
            (the order is shuffled per trade), and gives the final size.

Rules of engagement, enforced here in code (not just asked for in the prompt):
  - a direction that disagrees with v8's, or "skip", is size 0;
  - size above 1 needs at least one piece of named evidence, otherwise it is cut to 1;
  - both advisors at 0 = skip (the chair is not asked); the chair can never go above the bigger
    advisor size;
  - one advisor fails -> the chair decides with the other; the chair fails -> the smaller advisor size;
    every model fails, or the AI budget is used up -> NORMAL SIZE 1.0 (a tech problem is not a judgement);
  - the contest limits are applied afterwards by run_daily, whatever the size.
Every call is logged with its cost in logs/account2/judgements.csv (counted in the all-time $25), and the
whole decision, including the exact briefing and raw replies, goes into the hash-chained ledger
(agent/ledger.py) by run_daily.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from datetime import date

import numpy as np

from . import log
from .config import IMPROVE

MAX_SIZE = 1.5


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


def market_mood() -> dict:
    """VIX level, its 5-day change and VIX / VIX3M from the free market cache (empty if not cached)."""
    try:
        from .market import load
        m = load()
        if m.empty or "vix" not in m:
            return {}
        v = m["vix"].dropna()
        out = {"vix": round(float(v.iloc[-1]), 2), "vix_5d_change_pct": round(float(v.iloc[-1] / v.iloc[-6] - 1) * 100, 1)}
        if "vix3m" in m and m["vix3m"].notna().any():
            out["vix_over_vix3m"] = round(float(v.iloc[-1] / m["vix3m"].dropna().iloc[-1]), 3)
        out["as_of"] = str(v.index[-1])[:10]
        return out
    except Exception:
        return {}


def briefing(fc, idea, quote, spot: float, prices: dict | None, broker=None, params=None,
             extras: dict | None = None) -> str:
    """The facts every reviewer gets. `extras` (account 2 only) adds market mood, its record and lessons."""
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
    # Kronos is NOT given to the AI checks (decided 28 Nov 2026): its first outputs were implausible and there
    # are reports of a training-data leak that biases it. It is still logged each morning, for its live record only.
    if broker is not None:
        for name, fn in (("implied_volatility", "implied_vol"), ("news", "news")):
            try:
                v = getattr(broker, fn)(quote.long_symbol if name == "implied_volatility" else fc.symbol)
                if v:
                    b[name] = v
            except Exception:
                pass
    for k, v in (extras or {}).items():
        if v:
            b[k] = v
    return json.dumps(b, default=str)




# ---------------------------------------------------------------- the panel (account 2)

MISSION = """Mission: make each trade more profitable on average by sizing it to the evidence. Skip trades that
news or a scheduled event makes a coin toss, add size only when fresh evidence backs the forecast, and
otherwise leave the trade at normal size."""

RULES = """Rules of engagement (enforced in code):
- You only choose the SIZE of a trade the statistical model already chose: 0 = skip, 1 = normal, up to 1.5.
- With no clear evidence either way, answer size 1.0. Small doubts are not a reason to skip.
- A size above 1 needs at least one specific, fresh piece of evidence that supports the trade's direction.
- Name your evidence: the headline, event or reading. "Gut feel" is not evidence.
- The contest's risk limits are applied after you, whatever you answer."""

ADVISOR_SYSTEM = f"""You are an experienced options-trading reviewer in a paper-trading contest scored on profit first,
then small drawdowns. A statistical model has proposed one trade. You get a JSON briefing: the model's forecast,
recent prices, the option price, implied volatility, upcoming scheduled events (Fed, CPI, jobs, earnings),
recent news, market mood (VIX), a market playbook fitted on a short past (mild advice only), and, when
available, your panel's own recent record and lessons.

{MISSION}

{RULES}

Reply with ONE JSON object and nothing else:
{{"decision": "up" | "down" | "skip", "confidence": 0.0-1.0, "size": 0.0-1.5, "reason": "<= 25 words",
  "evidence": ["<each specific fact you relied on>"], "reasoning": "<= 120 words"}}
"decision" is the direction you expect over the trade's horizon ("skip" = do not trade)."""

CHAIR_SYSTEM = f"""You chair a two-person panel that sizes one options trade in a paper-trading contest scored on
profit first, then small drawdowns. A statistical model chose the trade. You get the briefing both advisors saw
and their answers, labelled Advisor A and Advisor B. They worked separately. Weigh their arguments against the
briefing: who used real evidence, who missed something, who is overconfident. Then give the final size.

{MISSION}

{RULES}
- Your size cannot be above the larger of the two advisors' sizes. If an advisor is missing, decide with the other.

Reply with ONE JSON object and nothing else:
{{"size": 0.0-1.5, "accepted": "A" | "B" | "both" | "neither", "reason": "<= 25 words",
  "reasoning": "<= 120 words"}}"""

DEFAULT_ADVISORS = "google:gemini-4-argon,openai:gpt-6.2-sol"
DEFAULT_CHAIR = "anthropic:claude-sonnet-5-5"


def _assign(spec: str, role: str):
    from .improve.settings import RoleAssignment
    vendor, model = (x.strip() for x in spec.split(":", 1))
    return RoleAssignment(role, vendor, model)


def panel() -> tuple[list, object]:
    """(advisor assignments, chair assignment) from JUDGE_ADVISORS / JUDGE_CHAIR or the agreed defaults."""
    adv = [_assign(x, "judge") for x in (os.getenv("JUDGE_ADVISORS") or DEFAULT_ADVISORS).split(",") if x.strip()]
    return adv, _assign(os.getenv("JUDGE_CHAIR") or DEFAULT_CHAIR, "judge_chair")


def parse_advisor(text: str) -> dict:
    v = parse(text)
    d = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    ev = d.get("evidence") or []
    v["evidence"] = [str(x)[:200] for x in ev][:6] if isinstance(ev, list) else [str(ev)[:200]]
    v["reasoning"] = str(d.get("reasoning", ""))[:1200]
    return v


def advisor_size(v: dict, bullish: bool) -> tuple[float, str]:
    """The size code allows for one advisor's answer, and a note when a rule changed it."""
    m = multiplier(v, bullish)
    if m > 1.0 and not [e for e in v.get("evidence", []) if e.strip()]:
        return 1.0, "size above 1 without named evidence, cut to 1"
    return m, ""


def parse_chair(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    d = json.loads(m.group(0))
    size = float(d.get("size"))
    if not np.isfinite(size):
        raise ValueError("size not a number")
    acc = str(d.get("accepted", "")).strip()
    return {"size": min(max(size, 0.0), MAX_SIZE), "accepted": acc if acc in ("A", "B", "both", "neither") else "",
            "reason": str(d.get("reason", ""))[:300], "reasoning": str(d.get("reasoning", ""))[:1200]}


def _budget_ok(a, system: str, prompt: str) -> tuple[bool, str]:
    from .improve.history import Paths, budget_status
    from .improve.llm import worst_case_cost

    bs = budget_status(IMPROVE.monthly_ai_budget_usd, IMPROVE.total_ai_budget_usd, Paths())
    worst = worst_case_cost(a, system, prompt) + IMPROVE.budget_reserve_usd
    if not bs["ok"] or bs["spent_total"] + worst > IMPROVE.total_ai_budget_usd \
            or bs["spent_month"] + worst > IMPROVE.monthly_ai_budget_usd:
        return False, "AI budget used up"
    return True, ""


def _call(llm, a, system: str, prompt: str, row: dict) -> tuple[str | None, dict]:
    """One model call: (raw text or None, call record). Logs the cost row for the budget."""
    rec = {"vendor": a.vendor, "model": a.model, "cost_usd": 0.0, "raw": None, "error": None}
    ok, why = _budget_ok(a, system, prompt)
    if not ok:
        rec["error"] = why
        return None, rec
    try:
        reply = llm.ask(a, system, prompt)
        rec.update(raw=reply.text, cost_usd=reply.cost_usd, input_tokens=reply.input_tokens,
                   output_tokens=reply.output_tokens)
        return reply.text, rec
    except Exception as e:
        billed = getattr(e, "charged", None)   # a refused or cut-off reply is still billed
        if billed is not None:
            rec.update(cost_usd=billed.cost_usd, input_tokens=billed.input_tokens, output_tokens=billed.output_tokens)
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
        return None, rec
    finally:
        log.append("judgements", {**row, "vendor": a.vendor, "model": a.model, "cost_usd": rec.get("cost_usd", 0.0),
                                  "input_tokens": rec.get("input_tokens"), "output_tokens": rec.get("output_tokens")})


def review(fc, idea, quote, spot: float, prices: dict | None = None, broker=None, params=None, llm=None,
           extras: dict | None = None, seed: str = "") -> tuple[float, str, dict]:
    """(final size 0..1.5, reason, full record for the ledger). Never raises."""
    from .improve.llm import LLM

    llm = llm or LLM()
    base = {"symbol": fc.symbol, "p_up": round(float(fc.p_up), 4), "structure": idea.structure, "bullish": idea.bullish}
    rec: dict = {"advisors": [], "chair": None}
    try:
        prompt = briefing(fc, idea, quote, spot, prices, broker, params, extras)
    except Exception as e:
        rec.update(final_size=1.0, fallback=f"briefing failed ({type(e).__name__}), normal size")
        log.append("judgements", {**base, "persona": "final", "decision": "error", "multiplier": 1.0,
                                  "reason": rec["fallback"]})
        return 1.0, rec["fallback"], rec
    rec["briefing"] = prompt
    rec["briefing_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    rec["rules_sha256"] = hashlib.sha256((ADVISOR_SYSTEM + CHAIR_SYSTEM).encode()).hexdigest()
    advisors, chair = panel()
    order = list(range(len(advisors)))
    random.Random(seed or prompt).shuffle(order)      # who is "A" changes per trade, so no brand is favoured
    for label, i in zip("ABCD", order):
        a = advisors[i]
        text, call = _call(llm, a, ADVISOR_SYSTEM, prompt, {**base, "persona": f"advisor {label}"})
        entry = {"label": label, **call, "size": None}
        if text is not None:
            try:
                v = parse_advisor(text)
                size, note = advisor_size(v, idea.bullish)
                entry.update(verdict=v, size=size, note=note)
            except Exception as e:
                entry["error"] = f"unreadable reply: {type(e).__name__}: {e}"[:300]
        rec["advisors"].append(entry)
    valid = [e for e in rec["advisors"] if e["size"] is not None]
    if not valid:
        why = "; ".join(f"{e['label']}: {e['error']}" for e in rec["advisors"]) or "no advisors set"
        final, reason = 1.0, f"no advisor answered ({why}), so normal size"
        rec["fallback"] = reason
    elif max(e["size"] for e in valid) <= 0:
        final = 0.0
        reason = "advisors say skip: " + " | ".join(f"{e['label']}: {e['verdict']['reason']}" for e in valid)
    else:
        cap = max(e["size"] for e in valid)
        cprompt = json.dumps({"briefing": json.loads(prompt), "trade_direction": "up" if idea.bullish else "down",
                              "advisors": {e["label"]: {"size_allowed": e["size"], **e["verdict"]} for e in valid},
                              "missing_advisors": [e["label"] for e in rec["advisors"] if e["size"] is None],
                              "largest_size_you_may_give": cap}, default=str)
        text, call = _call(llm, chair, CHAIR_SYSTEM, cprompt, {**base, "persona": "chair"})
        rec["chair"] = {**call, "prompt_sha256": hashlib.sha256(cprompt.encode()).hexdigest()}
        try:
            if text is None:
                raise RuntimeError(call["error"])
            c = parse_chair(text)
            final = min(c["size"], cap)
            rec["chair"]["verdict"] = c
            reason = c["reason"] + (f" (capped at {cap:g})" if c["size"] > cap else "")
        except Exception as e:
            final = min(e2["size"] for e2 in valid)
            reason = f"chair failed ({type(e).__name__}), so the smaller advisor size"
            rec["chair"]["error"] = rec["chair"].get("error") or f"{type(e).__name__}: {e}"[:300]
            rec["fallback"] = reason
    final = round(float(final), 3)
    rec["final_size"] = final
    rec["cost_usd"] = round(sum(e.get("cost_usd") or 0 for e in rec["advisors"]) +
                            ((rec["chair"] or {}).get("cost_usd") or 0), 6)
    log.append("judgements", {**base, "persona": "final", "decision": "skip" if final <= 0 else "trade",
                              "size": final, "multiplier": final, "reason": reason[:300], "cost_usd": 0.0})
    return final, reason, rec
