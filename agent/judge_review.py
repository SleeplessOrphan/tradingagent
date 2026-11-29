"""Weekly self-review for the account 2 AI Judge (Fridays, one call to the chair model, about 5 cents).

Code does the sums; the AI only reads them. The chair model gets the week's finished decisions (what the
panel saw in short, the size it chose, its reason, and the profit at normal size) and writes up to 5 short
lessons. Guard rails, enforced here:
  - a lesson must cite at least 3 of the given decisions as evidence (by their ledger number), so it does
    not learn from one fluke; lessons citing fewer, or unknown numbers, are dropped;
  - only the 5 newest lessons are kept (state/account2/judge_lessons.json); every version is also appended
    to logs/account2/lessons_history.jsonl and the ledger, so you can see how its thinking changed;
  - lessons are advice the panel sees in its briefing, never rule changes.
Fewer than 3 finished decisions in the last 7 days -> no call, nothing to learn yet.

    python -m agent.judge_review            # does nothing unless today is Friday
    python -m agent.judge_review --force
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import date, datetime, timedelta, timezone

from . import ledger, log

MIN_EVIDENCE = 3
KEEP = 5

SYSTEM = """You review your own past decisions as the chair of an AI panel that sizes options trades
(0 = skip, 1 = normal, up to 1.5) in a paper-trading contest scored on profit first. You get the week's finished
decisions with the profit each trade made at normal size and the value your sizing added, plus your current
lessons. Write up to 5 short lessons that would have made the sizing more profitable. Each lesson must cite at
least 3 decisions by their "seq" number as evidence. Do not invent rules; lessons are advice to yourself.
Keep a current lesson only if this week's evidence still supports it.
Reply with ONE JSON object and nothing else:
{"lessons": [{"lesson": "<= 30 words", "evidence": [<seq>, <seq>, <seq>]}]}"""


def _assignment():
    from .improve.settings import RoleAssignment
    from .judge import panel
    chair = panel()[1]
    return RoleAssignment("judge_review", chair.vendor, chair.model)


def week_decisions(today: date, days: int = 7) -> list[dict]:
    from .judge_score import finished
    since = (today - timedelta(days=days)).isoformat()
    out = []
    for d, o in finished():
        if o["status"] != "closed" or (o.get("closed_on") or "") < since:
            continue
        b = {}
        try:
            b = json.loads(d["judge"]["briefing"])
        except Exception:
            pass
        out.append({"seq": d["seq"], "date": d["date"], "symbol": d["plan_entry"]["symbol"],
                    "direction": "up" if d["plan_entry"]["bullish"] else "down",
                    "chance_up": d["plan_entry"]["p_up"], "size": d["size"], "reason": d.get("reason"),
                    "events": b.get("events"), "headlines": [n.get("headline") for n in b.get("news", [])][:4],
                    "profit_at_normal_size_usd": o["pnl_at_normal_size_usd"],
                    "value_added_usd": o["value_added_usd"].get("panel")})
    return out


def parse(text: str, allowed: set[int]) -> list[dict]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    out = []
    for item in json.loads(m.group(0)).get("lessons", [])[:KEEP]:
        try:
            ev = sorted({int(x) for x in item.get("evidence", [])} & allowed)
        except (TypeError, ValueError):
            continue
        text = str(item.get("lesson", "")).strip()[:300]
        if text and len(ev) >= MIN_EVIDENCE:
            out.append({"lesson": text, "evidence": ev})
    return out


def run(today: date | None = None, llm=None) -> dict:
    from . import config
    from .improve.llm import LLM
    from .judge import _call
    from .judge_score import lessons

    today = today or date.today()
    week = week_decisions(today)
    if len(week) < MIN_EVIDENCE:
        return {"ran": False, "why": f"only {len(week)} finished decisions this week (need {MIN_EVIDENCE})"}
    old = lessons()
    a = _assignment()
    prompt = json.dumps({"decisions": week, "current_lessons": old}, default=str)
    text, call = _call(llm or LLM(), a, SYSTEM, prompt, {"symbol": "", "persona": "weekly review"})
    if text is None:
        return {"ran": False, "why": call.get("error")}
    try:
        new = parse(text, {w["seq"] for w in week})
    except Exception as e:
        return {"ran": False, "why": f"unreadable reply: {e}"}
    body = {"updated": datetime.now(timezone.utc).replace(microsecond=0).isoformat(), "model": a.label,
            "lessons": new[:KEEP]}
    p = config.STATE_DIR / "account2" / "judge_lessons.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(body, indent=2))
    h = log.LOG_DIR / "account2" / "lessons_history.jsonl"
    h.parent.mkdir(parents=True, exist_ok=True)
    with h.open("a") as fh:
        fh.write(json.dumps({**body, "replaced": old, "cost_usd": call.get("cost_usd")}) + "\n")
    ledger.append("lessons", {"lessons": body["lessons"], "replaced": old, "raw": text, "cost_usd": call.get("cost_usd"),
                              "model": a.label})
    return {"ran": True, "lessons": body["lessons"], "cost_usd": call.get("cost_usd")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="run even if today is not Friday")
    args = ap.parse_args(argv)
    if date.today().weekday() != 4 and not args.force:
        print("weekly review runs on Fridays")
        return 0
    log.DIR = log.LOG_DIR / "account2"   # its cost row goes with the Judge's, in the $25
    print(json.dumps(run(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
