"""Plain-English write-up of every cycle, and the running list of promising-but-rejected ideas.

Both are produced by code from the attempt records and evaluation results, so they cost nothing.

scores/cycle_reports.jsonl   one entry per cycle: each idea's hypothesis, what was built, its numbers
                             against the champion and why it was promoted, rejected or not picked
scores/cycle_reports/<cycle>.md  the same as readable text
scores/promising.json        every tested version (all variants) that made money but did not take over,
                             with its strategy settings and scores; the planner gets the best of them
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from ..config import STRATEGY
from .history import Paths

CHECK_WORDS = {
    "beats_by_margin": "its average score across the six test periods was not higher than the champion's by enough",
    "wins_enough_windows": "it beat the champion in too few of the six test periods (one good stretch is not enough)",
    "holdout_not_worse": "it did clearly worse than the champion in the most recent six months",
    "drawdown_not_bigger": "its worst dip was more than 3 points bigger than the champion's",
    "has_trades": "it never traded",
    "no_window_much_worse": "it did clearly worse than the champion in at least one of the six test periods (no backsliding allowed)",
}
STRUCTURE_WORDS = {"debit": "debit spreads", "credit": "credit spreads", "single": "single options"}


def _pct(x, d=1):
    return "n/a" if x is None else f"{x * 100:+.{d}f}%"


def _dip(x):
    return "n/a" if x is None else f"{abs(x) * 100:.1f}%"


def strategy_changes(strategy: dict | None) -> dict:
    base = asdict(STRATEGY)
    return {k: v for k, v in (strategy or {}).items() if base.get(k) != v}


def describe_changes(ch: dict) -> str:
    """Strategy differences from the default, in words."""
    if not ch:
        return "the default trading rules (only the forecast model changed)"
    parts = []
    if "structure" in ch:
        parts.append(f"trades {STRUCTURE_WORDS.get(ch['structure'], ch['structure'])}")
    if "up_threshold" in ch or "down_threshold" in ch:
        parts.append(f"enters at {ch.get('up_threshold', STRATEGY.up_threshold):.0%} up / "
                     f"{1 - ch.get('down_threshold', STRATEGY.down_threshold):.0%} down confidence")
    if "direction" in ch:
        parts.append(ch["direction"].replace("_", " "))
    if "strike_offset_pct" in ch:
        parts.append(f"first strike {ch['strike_offset_pct'] * 100:g}% from the price")
    if "spread_width_pct" in ch:
        parts.append(f"strikes {ch['spread_width_pct'] * 100:g}% apart")
    if "target_dte" in ch:
        parts.append(f"options ~{ch['target_dte']} days to expiry")
    if "hold_days" in ch:
        parts.append(f"holds up to {ch['hold_days']} days")
    if ch.get("profit_take_pct"):
        parts.append(f"takes profit at {ch['profit_take_pct']:.0%}")
    if ch.get("stop_loss_pct"):
        parts.append(f"stops out at {ch['stop_loss_pct']:.0%} of max loss")
    if "risk_per_trade_pct" in ch:
        parts.append(f"risks {ch['risk_per_trade_pct'] * 100:g}% per trade")
    if ch.get("size_by_confidence"):
        parts.append("bets more when more confident")
    if "max_open_positions" in ch:
        parts.append(f"max {ch['max_open_positions']} open")
    if "max_new_trades_per_day" in ch:
        parts.append(f"max {ch['max_new_trades_per_day']} new a day")
    if "daily_loss_stop_pct" in ch:
        parts.append(f"stops for the day after a {ch['daily_loss_stop_pct'] * 100:g}% loss")
    if "horizon_days" in ch:
        parts.append(f"forecasts {ch['horizon_days']} days ahead")
    return ", ".join(parts) or "minor setting changes"


def dev_return(res: dict) -> float | None:
    """Compounded return over the test periods BEFORE the hidden last six months."""
    ws = [w for w in (res or {}).get("windows") or [] if not w.get("holdout")]
    if not ws:
        return None
    total = 1.0
    for w in ws:
        total *= 1 + (w.get("total_return") or 0.0)
    return round(total - 1, 6)


def why(rec: dict) -> str:
    out, g, adv = rec.get("outcome"), rec.get("gate") or {}, rec.get("adversary") or {}
    failed = [CHECK_WORDS.get(k, k) for k, ok in (g.get("checks") or {}).items() if not ok]
    if out == "promoted":
        return "It passed every test and took over as the new champion."
    if out == "not_selected":
        return ("Not sent to the final test: another idea in the same cycle scored higher on the test periods "
                "(only the best one of each cycle goes forward).")
    if out == "failed_gate":
        return "Failed the final test: " + "; ".join(failed) + "."
    if out == "rejected_by_adversary":
        s = f"The checking AI rejected it: {adv.get('summary') or rec.get('reason') or 'no reason given'}"
        s += (" It would also have failed the score test: " + "; ".join(failed) + ".") if failed else \
             (" It had passed the score test." if g else "")
        return s
    if out == "build_failed":
        return "The code never worked, even after one repair round."
    if out == "lookahead_detected":
        return "Caught peeking at future data, so it was thrown out."
    if out == "check_failed":
        return "Failed an automatic safety check (results changed between identical runs)."
    if out == "planner_failed":
        return "The planner's reply was unreadable, so there was nothing to build."
    if out == "skipped_budget":
        return "Skipped: the AI budget is used up."
    return f"Stopped: {rec.get('reason') or out}."


def _numbers(res: dict) -> dict:
    f = (res or {}).get("full") or {}
    return {"return": f.get("total_return"), "worst_dip": f.get("max_drawdown"), "trades": f.get("trades"),
            "win_rate": f.get("win_rate"), "score": (res or {}).get("wf_score"), "dev_score": (res or {}).get("dev_score"),
            "dev_return": dev_return(res)}


def idea_entry(rec: dict) -> dict:
    plan, m = rec.get("plan") or {}, rec.get("metrics") or {}
    ch = m.get("challenger") or {}
    changes = strategy_changes(ch.get("strategy"))
    built = None
    if ch:
        n = len([v for v in rec.get("variants", []) if not v.get("failed")])
        built = f"{n} working version(s); the best one {describe_changes(changes)}."
    return {"id": rec.get("id"), "title": plan.get("title"), "change_type": plan.get("change_type"),
            "hypothesis": plan.get("rationale"), "built": built, "outcome": rec.get("outcome"),
            "why": why(rec), "numbers": _numbers(ch) if ch else None, "strategy_changes": changes,
            "tier": rec.get("tier"), "cost_usd": rec.get("cost_usd")}


def cycle_report(records: list[dict]) -> dict | None:
    if not records:
        return None
    champ = next(((r.get("metrics") or {}).get("champion") for r in records if (r.get("metrics") or {}).get("champion")), None)
    rep = {"cycle": records[0].get("cycle"), "started_at": records[0].get("started_at"),
           "tier": records[0].get("tier"), "champion_key": records[0].get("champion_key"),
           "champion": _numbers(champ) if champ else None,
           "ideas": [idea_entry(r) for r in records],
           "cost_usd": round(sum(r.get("cost_usd") or 0 for r in records), 4)}
    promoted = [i for i in rep["ideas"] if i["outcome"] == "promoted"]
    good = [i for i in rep["ideas"] if (i["numbers"] or {}).get("return") and i["numbers"]["return"] > 0]
    rep["headline"] = (f"New champion: {promoted[0]['title']}." if promoted else
                       f"No change of champion. {len(good)} of {len(rep['ideas'])} ideas made money over 3 years.")
    return rep


def to_markdown(rep: dict) -> str:
    c = rep.get("champion") or {}
    lines = [f"# Cycle {rep['cycle']} ({rep.get('tier')} models, ${rep.get('cost_usd', 0):.3f})", "",
             rep["headline"], "",
             f"Champion to beat: {rep.get('champion_key')}: 3-year return {_pct(c.get('return'))}, worst dip "
             f"{_dip(c.get('worst_dip'))}, {c.get('trades')} trades, win rate {_pct(c.get('win_rate'), 0).lstrip('+')}.", ""]
    for i in rep["ideas"]:
        lines += [f"## {i['id']}: {i['title'] or '(no idea)'}", ""]
        if i.get("hypothesis"):
            lines += [f"**Idea:** {i['hypothesis']}", ""]
        if i.get("built"):
            lines += [f"**Built:** {i['built']}", ""]
        n = i.get("numbers")
        if n:
            lines += [f"**Result:** 3-year return {_pct(n['return'])}, worst dip {_dip(n['worst_dip'])}, "
                      f"{n['trades']} trades, win rate {_pct(n['win_rate'], 0).lstrip('+')}.", ""]
        lines += [f"**Outcome:** {i['why']}", ""]
    return "\n".join(lines)


def promising_from_results(rec: dict, paths: Paths) -> list[dict]:
    """Every tested variant of this attempt that made money over the dev periods but did not take over."""
    if rec.get("outcome") == "promoted":
        return []
    out = []
    plan = rec.get("plan") or {}
    for v in rec.get("variants") or []:
        if v.get("failed"):
            continue
        f = paths.results_dir / rec["id"] / v["key"] / "result.json"
        try:
            res = json.loads(f.read_text())["challenger"]
        except (OSError, ValueError, KeyError):
            continue
        dr = dev_return(res)
        if dr is None or dr <= 0:
            continue
        n = _numbers(res)
        out.append({"key": v["key"], "attempt_id": rec["id"], "title": plan.get("title"),
                    "change_type": plan.get("change_type"), "hypothesis": plan.get("rationale"),
                    "outcome": rec.get("outcome") if v["key"] == rec.get("best_variant") else "not_selected",
                    "why": why(rec) if v["key"] == rec.get("best_variant") else
                    "Another version of the same idea, or another idea, scored higher this cycle.",
                    "strategy_changes": strategy_changes(res.get("strategy")),
                    "strategy_text": describe_changes(strategy_changes(res.get("strategy"))),
                    "code": f"scores/attempts/code/{v['key']}.py", **n})
    return out


def update(records: list[dict], paths: Paths = Paths()) -> dict | None:
    """Write this cycle's report and add its promising versions to the running list."""
    rep = cycle_report(records)
    if rep is None:
        return None
    with (paths.scores / "cycle_reports.jsonl").open("a") as fh:
        fh.write(json.dumps(rep, default=str) + "\n")
    md_dir = paths.scores / "cycle_reports"
    md_dir.mkdir(parents=True, exist_ok=True)
    (md_dir / f"{str(rep['cycle']).replace(':', '')}.md").write_text(to_markdown(rep))
    pfile = paths.scores / "promising.json"
    current = json.loads(pfile.read_text()) if pfile.exists() else []
    seen = {p["key"] for p in current}
    for r in records:
        for p in promising_from_results(r, paths):
            if p["key"] not in seen:
                current.append(p)
                seen.add(p["key"])
    current.sort(key=lambda p: (p.get("dev_score") is not None, p.get("dev_score") or -9), reverse=True)
    pfile.write_text(json.dumps(current, indent=1, default=str))
    return rep


def for_planner(paths: Paths = Paths(), n: int = 10) -> list[dict]:
    """The best promising-but-rejected versions, WITHOUT any last-six-months numbers (those stay hidden)."""
    pfile = paths.scores / "promising.json"
    items = json.loads(pfile.read_text()) if pfile.exists() else []
    keep = ("attempt_id", "title", "change_type", "strategy_changes", "dev_score", "dev_return")
    out = []
    for p in items[:n]:
        d = {k: p.get(k) for k in keep}
        d["why_not_promoted"] = "not picked" if p.get("outcome") == "not_selected" else p.get("outcome")
        out.append(d)
    return out


def read_reports(paths: Paths = Paths()) -> list[dict]:
    f = paths.scores / "cycle_reports.jsonl"
    if not f.exists():
        return []
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()]


def sync(paths: Paths = Paths()) -> int:
    """Write reports for every recorded cycle that has none yet (the latest one, plus any missed)."""
    from .history import read_attempts

    done = {str(r.get("cycle")) for r in read_reports(paths)}
    by_cycle: dict[str, list] = {}
    for a in read_attempts(paths):
        if a.get("cycle") and str(a["cycle"]) not in done:
            by_cycle.setdefault(a["cycle"], []).append(a)
    for recs in by_cycle.values():
        update(recs, paths)
    return len(by_cycle)


backfill = sync


if __name__ == "__main__":
    print("cycles written:", sync())
