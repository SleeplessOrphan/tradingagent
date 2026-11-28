"""Nightly scoring and clone check for the account 2 AI Judge (no AI calls, $0).

1. Outcomes: for every judged trade whose account 1 twin has closed, adds an "outcome" line to the ledger:
   the profit the trade made at normal size (account 1's real fills x the plan's contract count) and the
   value each judge added: (its contracts / planned contracts - 1) x that profit. Judges scored on the same
   trades: the panel (what account 2 actually traded) and each advisor on its own.
2. Clone check: account 2 may only differ from account 1 in the number of contracts. Every account 2 entry
   must be on account 1's plan (same contract, same day, same limit price, the contract count the ledger
   records), and every exit must happen on the same day as account 1's twin. Anything else is listed.
3. Ledger check: the hash chain is verified (agent/ledger.py).
Writes scores/judge_report.json for the dashboard. Also gives the Judge its own track record each morning.

    python -m agent.judge_score
"""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

from . import ledger
from .plan import sized_qty


def _dirs():
    from . import config, log
    return log.LOG_DIR, config.STATE_DIR, config.SCORE_DIR


def _csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open() as fh:
        return list(csv.DictReader(fh))


def _json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def per_share_pnl(structure: str, entry: float, close: float) -> float:
    return (entry - close) if structure == "credit" else (close - entry)


def account1_results() -> dict[str, dict]:
    """{account 1 spread id: {"status", "pnl_per_contract", "closed_on"}} for finished account 1 trades."""
    logs, state, _ = _dirs()
    closes = {}
    for r in _csv(logs / "trades.csv"):
        if r.get("action") == "closed" and r.get("spread_id") and r.get("price"):
            try:
                closes[r["spread_id"]] = float(r["price"])
            except ValueError:
                pass
    out = {}
    for s in _json(state / "closed_positions.json", []):
        sid = s.get("id")
        if s.get("status") == "cancelled":
            out[sid] = {"status": "not filled", "pnl_per_contract": 0.0, "closed_on": s.get("closed_on")}
        elif s.get("status") == "closed" and sid in closes:
            out[sid] = {"status": "closed", "closed_on": s.get("closed_on"),
                        "pnl_per_contract": round(per_share_pnl(s.get("structure", "debit"),
                                                                float(s["entry_debit"]), closes[sid]) * 100, 2)}
    return out


def _judges(dec: dict) -> dict[str, int]:
    """Contracts each judge would have traded: the panel (actually traded) and each advisor alone."""
    plan_qty = int(dec["qty_plan"])
    out = {"panel": int(dec.get("qty_asked") or 0)}
    for a in (dec.get("judge") or {}).get("advisors", []):
        size = a.get("size")
        out[f"{a['vendor']}:{a['model']}"] = sized_qty(plan_qty, 1.0 if size is None else float(size))
    return out


def add_outcomes() -> int:
    """Append an outcome line for each finished judged trade that has none yet. Returns how many."""
    rows = ledger.read()
    done = {r.get("decision_seq") for r in rows if r.get("kind") == "outcome"}
    res = account1_results()
    n = 0
    for d in rows:
        if d.get("kind") != "decision" or d.get("dry_run") or d["seq"] in done:
            continue
        r = res.get((d.get("plan_entry") or {}).get("account1_spread_id"))
        if not r:
            continue
        plan_qty = int(d["qty_plan"])
        pnl_normal = round(r["pnl_per_contract"] * plan_qty, 2)
        added = {j: round((q / plan_qty - 1) * pnl_normal, 2) for j, q in _judges(d).items()}
        ledger.append("outcome", {"decision_seq": d["seq"], "decision_hash": d["hash"], "symbol": d["plan_entry"]["symbol"],
                                  "status": r["status"], "closed_on": r["closed_on"],
                                  "pnl_at_normal_size_usd": pnl_normal, "value_added_usd": added})
        n += 1
    return n


def finished() -> list[tuple[dict, dict]]:
    rows = ledger.read()
    dec = {r["seq"]: r for r in rows if r.get("kind") == "decision"}
    return [(dec[o["decision_seq"]], o) for o in rows if o.get("kind") == "outcome" and o["decision_seq"] in dec]


def _confidence_hits(d: dict, o: dict, judge: str) -> list[tuple[float, int]]:
    """(chance the trade wins as this judge stated it, 1 if it won) for the Brier score."""
    won = int(o["pnl_at_normal_size_usd"] > 0)
    out = []
    for a in (d.get("judge") or {}).get("advisors", []):
        v = a.get("verdict")
        if judge == f"{a['vendor']}:{a['model']}" and v and v["decision"] != "skip":
            same = (v["decision"] == "up") == bool(d["plan_entry"]["bullish"])
            out.append((v["confidence"] if same else 1 - v["confidence"], won))
    return out


def scores() -> dict:
    """Per judge: trades, value added, skips that dodged a loss, sized-up trades, Brier score."""
    pairs = [(d, o) for d, o in finished() if o["status"] == "closed"]
    judges = sorted({j for d, _ in pairs for j in _judges(d)}, key=lambda j: (j != "panel", j))
    out = {}
    for j in judges:
        rows = [(d, o, _judges(d).get(j)) for d, o in pairs if j in _judges(d)]
        skips = [(d, o) for d, o, q in rows if q == 0]
        ups = [(d, o) for d, o, q in rows if q > int(d["qty_plan"])]
        hits = [h for d, o, _ in rows for h in _confidence_hits(d, o, j)]
        out[j] = {"trades": len(rows),
                  "value_added_usd": round(sum(o["value_added_usd"].get(j, 0.0) for _, o, _ in rows), 2),
                  "skipped": len(skips), "skips_that_dodged_a_loss": sum(1 for _, o in skips if o["pnl_at_normal_size_usd"] < 0),
                  "sized_up": len(ups),
                  "sized_up_avg_profit_usd": round(sum(o["pnl_at_normal_size_usd"] for _, o in ups) / len(ups), 2) if ups else None,
                  "all_trades_avg_profit_usd": round(sum(o["pnl_at_normal_size_usd"] for _, o, _ in rows) / len(rows), 2) if rows else None,
                  "brier": round(sum((p - w) ** 2 for p, w in hits) / len(hits), 4) if hits else None}
    return out


def clone_check(today: date | None = None) -> list[str]:
    """Every way account 2 differs from account 1 other than the contract count. Empty = a true clone."""
    logs, state, _ = _dirs()
    today = today or date.today()
    issues = []
    decided = {r.get("account2_spread_id"): r for r in ledger.read() if r.get("kind") == "decision"}
    for r in _csv(logs / "account2" / "trades.csv"):
        if r.get("action") != "open":
            continue
        day = (r.get("run_at") or "")[:10]
        plan = _json(state / "plans" / f"{day}.json", None)
        if plan is None:
            issues.append(f"{day} {r['symbol']}: account 2 opened a trade with no plan from account 1")
            continue
        match = [e for e in plan.get("entries", []) if e.get("placed") and e["long_symbol"] == r.get("long_symbol")
                 and (e.get("short_symbol") or "") == (r.get("short_symbol") or "")]
        if not match:
            issues.append(f"{day} {r['symbol']}: account 2 bought {r.get('long_symbol')}, which is not on account 1's plan")
            continue
        e = match[0]
        try:
            if abs(float(r.get("price") or 0) - float(e["limit"])) > 1e-6:
                issues.append(f"{day} {r['symbol']}: limit price {r.get('price')} differs from the plan's {e['limit']}")
        except ValueError:
            pass
        d = decided.get(r.get("spread_id"))
        if d is None:
            issues.append(f"{day} {r['symbol']}: no Judge decision in the ledger for this trade")
        elif str(d.get("qty_used")) != str(r.get("qty")):
            issues.append(f"{day} {r['symbol']}: {r.get('qty')} contracts, but the ledger says {d.get('qty_used')}")
    # exits: same day as account 1's twin (matched on contract and opening day)
    a1 = {(s["long_symbol"], s["opened_on"]): s for s in _json(state / "closed_positions.json", []) +
          _json(state / "positions.json", [])}
    for s in _json(state / "account2" / "closed_positions.json", []) + _json(state / "account2" / "positions.json", []):
        if s.get("status") == "cancelled" or s.get("model_key") == "adopted":
            continue
        twin = a1.get((s["long_symbol"], s["opened_on"]))
        if twin is None:
            issues.append(f"{s['opened_on']} {s['symbol']}: account 2 holds {s['long_symbol']}, account 1 has no twin")
            continue
        c1, c2 = twin.get("closed_on") or "", s.get("closed_on") or ""
        if twin.get("status") == "cancelled":
            issues.append(f"{s['opened_on']} {s['symbol']}: filled on account 2 but not on account 1")
        elif c1 != c2 and (c1 or c2) and min(x for x in (c1, c2) if x) < today.isoformat():
            issues.append(f"{s['opened_on']} {s['symbol']}: closed on {c1 or 'not yet'} in account 1, "
                          f"{c2 or 'not yet'} in account 2")
    return issues


def lessons() -> list[dict]:
    _, state, _ = _dirs()
    return _json(state / "account2" / "judge_lessons.json", {}).get("lessons", [])


def recent_record(n: int = 10) -> dict:
    pairs = [(d, o) for d, o in finished() if o["status"] == "closed"]
    if not pairs:
        return {}
    s = scores().get("panel", {})
    return {"finished_trades": s.get("trades"), "value_added_usd": s.get("value_added_usd"),
            "skipped": s.get("skipped"), "skips_that_dodged_a_loss": s.get("skips_that_dodged_a_loss"),
            "sized_up": s.get("sized_up"), "sized_up_avg_profit_usd": s.get("sized_up_avg_profit_usd"),
            "all_trades_avg_profit_usd": s.get("all_trades_avg_profit_usd"),
            "last_decisions": [{"date": d["date"], "symbol": d["plan_entry"]["symbol"], "size": d["size"],
                                "reason": (d.get("reason") or "")[:160],
                                "profit_at_normal_size_usd": o["pnl_at_normal_size_usd"],
                                "value_added_usd": o["value_added_usd"].get("panel")}
                               for d, o in pairs[-n:]]}


def briefing_extras() -> dict:
    """What account 2's panel sees on top of the shared briefing."""
    from .judge import market_mood
    return {"market_mood": market_mood(), "your_recent_record": recent_record(), "your_lessons": lessons()}


def report() -> dict:
    added = add_outcomes()
    v = ledger.verify()
    rep = {"ledger": v, "new_outcomes": added, "scores": scores(), "clone_issues": clone_check(),
           "lessons": lessons(),
           "note": "value added = (contracts the judge chose / planned contracts - 1) x the trade's profit at normal "
                   "size, from account 1's real fills; all judges are scored on the same trades"}
    _, _, scores_dir = _dirs()
    scores_dir.mkdir(parents=True, exist_ok=True)
    (scores_dir / "judge_report.json").write_text(json.dumps(rep, indent=2, default=str))
    return rep


def main() -> int:
    rep = report()
    print(json.dumps({k: rep[k] for k in ("ledger", "new_outcomes", "scores", "clone_issues")}, indent=2, default=str))
    if not rep["ledger"]["ok"]:
        print("::error::the Judge's decision ledger failed its check: " + str(rep["ledger"]["problem"]))
    for i in rep["clone_issues"]:
        print("::warning::clone check: " + i)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
