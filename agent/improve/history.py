"""The loop's records, all plain files in scores/ so they are committed with everything else.

scores/attempts.jsonl         one line per attempt (successes and failures), the planner's memory
scores/champion_history.json  every champion version: when, what changed, its locked-period metrics
scores/ai_spend.json          AI cost per month, per vendor and per role (enforces the caps)
scores/escalation.json        which model tier is in use, and when each tier started
scores/attempts/code/         the code of every challenger, kept as evidence
scores/attempts/results/      evaluation output (metrics, equity curves) per attempt
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..config import ROOT, SCORE_DIR


@dataclass
class Paths:
    scores: Path = SCORE_DIR
    challengers: Path = ROOT / "agent" / "models" / "challengers"

    @property
    def attempts(self) -> Path:
        return self.scores / "attempts.jsonl"

    @property
    def champions(self) -> Path:
        return self.scores / "champion_history.json"

    @property
    def spend(self) -> Path:
        return self.scores / "ai_spend.json"

    @property
    def judge_log(self) -> Path:
        """Account 2's AI trade-judge calls (logged by the trading runs, cost column cost_usd)."""
        return self.scores.parent / "logs" / "account2" / "judgements.csv"

    @property
    def judge_logs(self) -> list[Path]:
        """Every live AI trade check: account 2's judge and account 3's debate club."""
        return [self.judge_log, self.scores.parent / "logs" / "account3" / "judgements.csv"]

    @property
    def escalation(self) -> Path:
        return self.scores / "escalation.json"

    @property
    def code_dir(self) -> Path:
        return self.scores / "attempts" / "code"

    @property
    def results_dir(self) -> Path:
        return self.scores / "attempts" / "results"


def now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def read_attempts(paths: Paths = Paths()) -> list[dict]:
    if not paths.attempts.exists():
        return []
    return [json.loads(line) for line in paths.attempts.read_text().splitlines() if line.strip()]


def append_attempt(record: dict, paths: Paths = Paths()) -> None:
    paths.attempts.parent.mkdir(parents=True, exist_ok=True)
    with paths.attempts.open("a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def read_champions(paths: Paths = Paths()) -> list[dict]:
    return json.loads(paths.champions.read_text()) if paths.champions.exists() else []


def record_champion(report: dict, version: str, change: str, attempt_id: str | None = None,
                    paths: Paths = Paths()) -> dict:
    hist = read_champions(paths)
    entry = {
        "version": version,
        "model_key": report.get("model_key"),
        "model": report.get("model"),
        "promoted_at": now().isoformat(),
        "attempt_id": attempt_id,
        "change": change,
        "locked_score": report.get("locked_score"),
        "locked": report.get("locked"),
        "full": report.get("full"),
        "period": report.get("period"),
        "locked_test_period": report.get("locked_test_period"),
    }
    hist.append(entry)
    paths.champions.parent.mkdir(parents=True, exist_ok=True)
    paths.champions.write_text(json.dumps(hist, indent=2, default=str))
    return entry


def read_spend(paths: Paths = Paths()) -> dict:
    return json.loads(paths.spend.read_text()) if paths.spend.exists() else {}


def month_key(t: datetime | None = None) -> str:
    return (t or now()).strftime("%Y-%m")


def month_spend(paths: Paths = Paths(), month: str | None = None) -> float:
    return float(read_spend(paths).get(month or month_key(), {}).get("total_usd", 0.0))


def add_spend(vendor: str, role: str, cost: float, tokens_in: int, tokens_out: int,
              paths: Paths = Paths()) -> None:
    s = read_spend(paths)
    m = s.setdefault(month_key(), {"total_usd": 0.0, "by_vendor": {}, "by_role": {}})
    m["total_usd"] = round(m["total_usd"] + cost, 6)
    day = now().date().isoformat()
    m.setdefault("by_day", {})[day] = round(m.get("by_day", {}).get(day, 0.0) + cost, 6)
    for bucket, name in (("by_vendor", vendor), ("by_role", role)):
        b = m[bucket].setdefault(name, {"usd": 0.0, "calls": 0, "input_tokens": 0, "output_tokens": 0})
        b["usd"] = round(b["usd"] + cost, 6)
        b["calls"] += 1
        b["input_tokens"] += tokens_in
        b["output_tokens"] += tokens_out
    paths.spend.parent.mkdir(parents=True, exist_ok=True)
    paths.spend.write_text(json.dumps(s, indent=2))


def judge_spend(paths: Paths = Paths(), month: str | None = None) -> float:
    """What the live AI trade checks (account 2 judge, account 3 debate) have cost (all time, or one month "YYYY-MM")."""
    import csv

    total = 0.0
    for f in paths.judge_logs:
        if not f.exists():
            continue
        with f.open() as fh:
            for r in csv.DictReader(fh):
                if month and not (r.get("run_at") or "").startswith(month):
                    continue
                try:
                    total += float(r.get("cost_usd") or 0)
                except ValueError:
                    pass
    return round(total, 6)


def total_spend(paths: Paths = Paths()) -> float:
    """Everything the AIs have cost: the improvement loop plus account 2's trade judge."""
    loop = sum(float(m.get("total_usd", 0.0)) for m in read_spend(paths).values())
    return round(loop + judge_spend(paths), 6)


def month_cap(month: str | None = None) -> float:
    """This month's AI budget (loop + Judges): IMPROVE.monthly_ai_budget_usd unless Kirsten set another for it."""
    from ..config import IMPROVE
    return float(dict(IMPROVE.monthly_ai_budget_overrides).get(month or month_key(), IMPROVE.monthly_ai_budget_usd))


def ai_caps(paths: Paths = Paths(), t: datetime | None = None) -> tuple[float, float]:
    """(monthly, all-time) caps for budget_status. The budget is per month, so the all-time cap is simply what
    earlier months spent plus this month's budget: a new month starts a fresh budget."""
    m = month_key(t or now())
    cap = month_cap(m)
    before = total_spend(paths) - month_spend(paths, m) - judge_spend(paths, m)
    return cap, round(before + cap, 6)


def budget_status(monthly_cap: float, total_cap: float, paths: Paths = Paths(), t: datetime | None = None) -> dict:
    """Cycles run back to back until a cap is hit (see ai_caps: a fresh budget each month)."""
    t = t or now()
    spent_month = float(read_spend(paths).get(month_key(t), {}).get("total_usd", 0.0)) + judge_spend(paths, month_key(t))
    spent_total = total_spend(paths)
    reason = None
    if spent_total >= total_cap:
        reason = f"total AI budget of ${total_cap:g} used (${spent_total:.2f}); a new budget starts next month"
    elif spent_month >= monthly_cap:
        reason = f"monthly AI budget of ${monthly_cap:g} reached"
    return {"ok": reason is None, "reason": reason, "spent_month": round(spent_month, 4),
            "spent_total": round(spent_total, 4)}


def current_tier(tiers: list[str], tier_hours: float, total_cap: float, paths: Paths = Paths(),
                 t: datetime | None = None, forced: str | None = None) -> dict:
    """The model tier for this cycle. Starts on tiers[0]; steps up one tier after `tier_hours`, or (from
    the second tier on) as soon as the tier has spent its share of the budget left when it started, so
    every tier gets a turn before the money runs out. The last tier keeps going until the cap."""
    t = t or now()
    if forced in tiers:
        return {"tier": forced, "forced": True}
    state = json.loads(paths.escalation.read_text()) if paths.escalation.exists() else {"stages": []}
    stages = state["stages"]
    spent = total_spend(paths)

    def start(idx: int) -> None:
        left = max(total_cap - spent, 0.0)
        remaining_tiers = len(tiers) - idx
        share = None if idx == 0 or remaining_tiers == 1 else round(left / remaining_tiers, 4)
        stages.append({"tier": tiers[idx], "started_at": t.isoformat(), "spent_at_start": round(spent, 6),
                       "share_usd": share})

    if not stages:
        start(0)
    elif stages[-1]["started_at"][:7] < month_key(t):   # a new month's budget: the ladder starts again on cheap
        stages[-1]["ended_at"] = t.isoformat()
        start(0)
    while True:
        cur = stages[-1]
        idx = tiers.index(cur["tier"]) if cur["tier"] in tiers else 0
        if idx >= len(tiers) - 1:
            break
        age_h = (t - datetime.fromisoformat(cur["started_at"])).total_seconds() / 3600
        used = spent - cur["spent_at_start"]
        if age_h >= tier_hours or (cur.get("share_usd") is not None and used >= cur["share_usd"]):
            cur["ended_at"] = t.isoformat()
            start(idx + 1)
            continue
        break
    paths.escalation.parent.mkdir(parents=True, exist_ok=True)
    paths.escalation.write_text(json.dumps(state, indent=2))
    cur = stages[-1]
    return {"tier": cur["tier"], "started_at": cur["started_at"], "share_usd": cur.get("share_usd"),
            "spent_in_tier": round(spent - cur["spent_at_start"], 4), "stages": stages, "forced": False}
