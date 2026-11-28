"""Phase 2: one attempt of the recursive self-improvement loop.

    planner (idea) -> coder (challenger code) -> automatic checks -> backtest vs champion
        -> adversary (tries to break it) -> gate (scoring.gate on the locked test period) -> promote or not

A promoted challenger immediately becomes the champion, so every cycle is judged against the best
model found so far. The model that actually trades follows the champion at most once a day.

Every attempt is appended to scores/attempts.jsonl, whatever happens, so the planner learns from
failures as well as successes. Run every hour by .github/workflows/improve.yml.

    python -m agent.improve.loop [--source auto|alpaca|yfinance|synthetic] [--years N] [--fake]

--fake uses a scripted stand-in for all three AIs and writes to data/cache/fake_improve/ instead of
scores/, so it costs nothing and never touches the live champion.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from .. import scoring
from ..config import BACKTEST, CACHE_DIR, IMPROVE, LOG_DIR, ROOT, SCORE_DIR, TRAIN_UNIVERSE, WATCHLIST
from ..models import champion_key
from . import guards, prompts
from .history import (Paths, add_spend, append_attempt, month_spend, now, read_attempts, read_champions,
                      record_champion)
from .llm import LLM, FakeLLM, LLMError
from .settings import assignments


class BudgetExceeded(RuntimeError):
    pass


# ----------------------------------------------------------------------------- helpers
def parse_json(text: str) -> dict:
    """First JSON object in a reply (tolerates code fences and stray prose)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    return text.strip() + "\n"


def slug(text: str, n: int = 30) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (text or "idea").lower()).strip("_")
    return (s[:n].rstrip("_")) or "idea"


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def live_summary(log_dir: Path = LOG_DIR) -> dict:
    bal = _read_csv(log_dir / "balances.csv")
    trades = _read_csv(log_dir / "trades.csv")
    events = _read_csv(log_dir / "events.csv")
    out: dict = {"balance_rows": len(bal), "trade_rows": len(trades),
                 "recent_errors": [e["message"] for e in events if e.get("level") == "error"][-5:]}
    if bal:
        first, last = float(bal[0]["equity"]), float(bal[-1]["equity"])
        out.update(start_equity=first, last_equity=last, live_return=round(last / first - 1, 4))
    return out


def _feedback(a: dict) -> dict:
    """What the planner may learn from a past attempt, with every locked-period number removed."""
    g, adv, m = a.get("gate") or {}, a.get("adversary") or {}, a.get("metrics") or {}
    out = {"n": a.get("number"), "title": (a.get("plan") or {}).get("title"),
           "change_type": (a.get("plan") or {}).get("change_type"), "outcome": a.get("outcome")}
    if g:
        out["gate_checks_failed"] = [k for k, ok in (g.get("checks") or {}).items() if not ok]
        out["prelock_score_vs_champion"] = round((g.get("challenger_prelock_score") or 0)
                                                 - (g.get("champion_prelock_score") or 0), 4)
    if adv:
        out["adversary"] = {"verdict": adv.get("verdict"), "lookahead_risk": adv.get("lookahead_risk"),
                            "overfitting_risk": adv.get("overfitting_risk")}
    if a.get("outcome") in ("build_failed", "check_failed", "lookahead_detected", "error", "planner_failed"):
        out["reason"] = a.get("reason")
    if m.get("challenger"):
        out["prelock"] = m["challenger"].get("prelock")
    return out


def planner_context(paths: Paths, champ_key: str) -> dict:
    """Everything the planner sees. Deliberately NO locked-period numbers: ideas chosen by looking at
    the locked period would quietly fit it. The planner works from pre-lock results and live trading."""
    champ_file = SCORE_DIR / "champion.json"
    champ = json.loads(champ_file.read_text()) if champ_file.exists() else {}
    comp_file = SCORE_DIR / "comparison.json"
    comp = json.loads(comp_file.read_text()) if comp_file.exists() else {}
    attempts = read_attempts(paths)
    return {
        "note": "Locked-period results are hidden from you on purpose. Metrics below are for the period "
                "BEFORE the locked test period (prelock) unless stated otherwise.",
        "champion": {"model_key": champ_key, "version": champ.get("champion"), "prelock": champ.get("prelock")},
        "base_models": {k: {"prelock": r.get("prelock")} for k, r in (comp.get("results") or {}).items()},
        "past_attempts": [_feedback(a) for a in attempts[-25:]],
        "challengers_judged_since_last_promotion": judged_since_promotion(attempts),
        "live": live_summary(),
    }


def _subprocess_env() -> dict:
    """No secrets for AI-written code: drop anything that looks like a key, token or secret."""
    keep = {}
    for k, v in os.environ.items():
        if re.search(r"KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL", k, re.I):
            continue
        keep[k] = v
    keep["PYTHONPATH"] = str(ROOT)
    return keep


def run_evaluation(code_file: Path, key: str, champ_key: str, prices_file: Path, out_dir: Path,
                   years: float | None, champ_file: Path | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "result.json"
    cmd = [sys.executable, "-m", "agent.improve.evaluate", "--challenger-file", str(code_file),
           "--key", key, "--champion-key", champ_key, "--prices", str(prices_file), "--out", str(out)]
    if years:
        cmd += ["--years", str(years)]
    if champ_file:
        cmd += ["--champion-file", str(champ_file)]
    try:
        proc = subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True,
                              timeout=IMPROVE.eval_timeout_seconds)
    except subprocess.TimeoutExpired:
        return {"error": f"evaluation timed out after {IMPROVE.eval_timeout_seconds}s"}
    if not out.exists():
        return {"error": f"evaluation crashed (exit {proc.returncode}): {proc.stderr[-1500:]}"}
    return json.loads(out.read_text())


def current_champion(paths: Paths) -> tuple[str, Path | None]:
    """(model key, challenger file or None for a built-in model) of the champion for these paths."""
    from ..models import MODEL_KEYS
    from ..models.challengers import DIR as LIVE_CHALLENGERS

    f = paths.scores / "champion.json"
    key = json.loads(f.read_text()).get("model_key") if f.exists() else None
    key = key or champion_key()
    if key in MODEL_KEYS:
        return key, None
    for d in (paths.challengers, LIVE_CHALLENGERS):
        if (d / f"{key}.py").exists():
            return key, d / f"{key}.py"
    return champion_key(), None


def _write_champion(report: dict, version: str, paths: Paths) -> None:
    if paths.scores.resolve() == SCORE_DIR.resolve():
        scoring.save_champion(report, version)
    else:  # fake / test runs: same files, other folder
        paths.scores.mkdir(parents=True, exist_ok=True)
        rep = {**report, "champion": version, "saved_at": now().isoformat()}
        for name in (f"champion_{version}.json", "champion.json"):
            (paths.scores / name).write_text(json.dumps(rep, indent=2, default=str))


def promote(key: str, code: str, attempt: dict, evaluation: dict, paths: Paths) -> str:
    hist = read_champions(paths)
    if not hist:  # make the starting point visible on the scoreboard
        record_champion({**evaluation["champion"], "model_key": evaluation["champion_key"]}, "v1",
                        change="starting champion (recorded at first promotion)", paths=paths)
        hist = read_champions(paths)
    version = f"v{len(hist) + 1}"
    paths.challengers.mkdir(parents=True, exist_ok=True)
    (paths.challengers / f"{key}.py").write_text(code)
    index_file = paths.challengers / "index.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else {}
    index[key] = {"attempt_id": attempt["id"], "title": attempt["plan"].get("title"),
                  "version": version, "promoted_at": now().isoformat(),
                  "planner": attempt["roles"]["planner"], "coder": attempt["roles"]["coder"]}
    index_file.write_text(json.dumps(index, indent=2))
    report = {**evaluation["challenger"], "model_key": key, "attempt_id": attempt["id"],
              "change": attempt["plan"].get("title")}
    _write_champion(report, version, paths)
    record_champion(report, version, change=attempt["plan"].get("title"), attempt_id=attempt["id"], paths=paths)
    return version


def judged_since_promotion(attempts: list[dict]) -> int:
    """Challengers that reached the gate since the last promotion (how often the locked period was reused)."""
    n = 0
    for a in reversed(attempts):
        if a.get("outcome") == "promoted":
            break
        if a.get("gate") is not None:
            n += 1
    return n


# ----------------------------------------------------------------------------- the attempt
def run_attempt(llm, paths: Paths = Paths(), source: str = "auto", years: float | None = None,
                prices: dict | None = None) -> dict:
    attempts = read_attempts(paths)
    n = len(attempts) + 1
    started = now()
    roles = assignments(n)
    attempt: dict = {
        "id": f"{started.date().isoformat()}-{n:03d}", "number": n, "started_at": started.isoformat(),
        "roles": {r: {"vendor": a.vendor, "model": a.model} for r, a in roles.items()},
        "calls": [], "plan": {}, "coder_rounds": 0, "static_problems": [], "checks": {},
        "outcome": None, "reason": None,
    }

    def ask(role: str, system: str, prompt: str):
        if month_spend(paths) >= IMPROVE.monthly_ai_budget_usd:
            raise BudgetExceeded(f"monthly AI budget of ${IMPROVE.monthly_ai_budget_usd:g} reached")
        reply = llm.ask(roles[role], system, prompt)
        add_spend(reply.vendor, role, reply.cost_usd, reply.input_tokens, reply.output_tokens, paths)
        attempt["calls"].append({"role": role, "vendor": reply.vendor, "model": reply.model,
                                 "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                                 "cost_usd": reply.cost_usd})
        return reply.text

    before = guards.fingerprint()
    champ_key, champ_file = current_champion(paths)
    attempt["champion_key"] = champ_key
    tmp = Path(tempfile.mkdtemp(prefix="improve_"))
    try:
        # 1. planner
        text = ask("planner", prompts.PLANNER_SYSTEM, prompts.planner_prompt(planner_context(paths, champ_key)))
        try:
            plan = parse_json(text)
            assert plan.get("title") and plan.get("spec")
        except Exception:
            attempt.update(outcome="planner_failed", reason="planner reply was not a valid plan",
                           planner_reply=text[:2000])
            return attempt
        attempt["plan"] = {k: plan.get(k) for k in ("title", "change_type", "rationale", "spec")}
        key = f"c{n:03d}_{slug(plan['title'])}"
        attempt["challenger_key"] = key

        # data for the evaluation subprocess (loaded here, so the child needs no keys or network)
        if prices is None:
            from ..data import load_prices
            bt = replace(BACKTEST, years=years) if years else BACKTEST
            universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
            prices = load_prices(universe, years=bt.years + bt.warmup_years, source=source)
        prices_file = tmp / "prices.pkl"
        prices_file.write_bytes(pickle.dumps(prices))

        # 2. coder, with one repair round after a failed check
        feedback, code, evaluation = None, "", None
        result_dir = paths.results_dir / attempt["id"]
        for rnd in range(1, IMPROVE.max_coder_rounds + 1):
            attempt["coder_rounds"] = rnd
            code = extract_code(ask("coder", prompts.CODER_SYSTEM, prompts.coder_prompt(attempt["plan"], feedback)))
            paths.code_dir.mkdir(parents=True, exist_ok=True)
            code_file = paths.code_dir / f"{key}.py"
            code_file.write_text(code)
            problems = guards.static_check(code)
            attempt["static_problems"] = problems
            if problems:
                feedback = "Static check failed:\n- " + "\n- ".join(problems)
                evaluation = None
                continue
            evaluation = run_evaluation(code_file, key, champ_key, prices_file, result_dir, years, champ_file)
            attempt["checks"] = evaluation.get("checks", {})
            if evaluation.get("error"):
                feedback = f"Evaluation error:\n{evaluation['error']}\n{evaluation.get('traceback', '')[-1500:]}"
                continue
            if evaluation.get("failed_check"):
                feedback = f"Runtime check failed: {attempt['checks'][evaluation['failed_check']]['detail']}"
                continue
            feedback = None
            break
        if feedback:
            if attempt["static_problems"]:
                attempt.update(outcome="build_failed", reason=feedback[:500])
            elif evaluation and evaluation.get("failed_check") == "lookahead":
                attempt.update(outcome="lookahead_detected", reason=feedback[:500])
            elif evaluation and evaluation.get("failed_check"):
                attempt.update(outcome="check_failed", reason=feedback[:500])
            else:
                attempt.update(outcome="build_failed", reason=feedback[:500])
            return attempt

        attempt["metrics"] = {
            role: {k: evaluation[role].get(k) for k in ("model_key", "full", "prelock", "locked", "locked_thirds",
                                                        "locked_score", "period", "locked_test_period")}
            for role in ("champion", "challenger")
        }

        # 3. protected files must be untouched
        diff = guards.changed(before, guards.fingerprint())
        attempt["protected_changed"] = diff

        # 4. adversary
        try:
            review = parse_json(ask("adversary", prompts.ADVERSARY_SYSTEM,
                                    prompts.adversary_prompt(attempt["plan"], code, evaluation, diff)))
        except (ValueError, json.JSONDecodeError):
            review = {"verdict": "reject", "issues": ["adversary reply was not valid JSON"], "summary": "unreadable"}
        attempt["adversary"] = {k: review.get(k) for k in ("verdict", "lookahead_risk", "overfitting_risk",
                                                           "protected_changes", "issues", "summary")}

        # 5. gate (protected scoring code)
        margin = scoring.required_margin(IMPROVE.gate_margin, IMPROVE.margin_growth,
                                         judged_since_promotion(attempts))
        gate = scoring.gate(evaluation["challenger"], evaluation["champion"], margin,
                            IMPROVE.prelock_tolerance, IMPROVE.min_thirds_won)
        attempt["gate"] = gate

        if diff:
            attempt.update(outcome="protected_change", reason=f"protected files changed: {diff}")
        elif str(review.get("verdict", "")).lower() != "approve":
            attempt.update(outcome="rejected_by_adversary", reason=review.get("summary") or "; ".join(review.get("issues") or []))
        elif not gate["passed"]:
            failed = [k for k, ok in gate["checks"].items() if not ok]
            attempt.update(outcome="failed_gate", reason=f"failed: {', '.join(failed)} (delta {gate['delta']:+.4f})")
        else:  # the bar rises now; the traded model follows at most once a day (models.live_key)
            version = promote(key, code, attempt, evaluation, paths)
            attempt.update(outcome="promoted", reason=f"new champion {version} (delta {gate['delta']:+.4f})",
                           champion_version=version)
        return attempt
    except BudgetExceeded as e:
        attempt.update(outcome="skipped_budget", reason=str(e))
        return attempt
    except LLMError as e:
        attempt.update(outcome="error", reason=str(e)[:500])
        return attempt
    finally:
        attempt["finished_at"] = now().isoformat()
        attempt["cost_usd"] = round(sum(c["cost_usd"] for c in attempt["calls"]), 6)
        append_attempt(attempt, paths)
        for f in tmp.glob("*"):
            f.unlink()
        tmp.rmdir()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one self-improvement attempt")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None, help="shorter backtest (quick checks only)")
    ap.add_argument("--fake", action="store_true", help="scripted AIs, writes to data/cache/fake_improve/")
    args = ap.parse_args(argv)
    if args.fake:
        base = CACHE_DIR / "fake_improve"
        paths = Paths(scores=base / "scores", challengers=base / "challengers")
        llm = FakeLLM()
    else:
        paths, llm = Paths(), LLM()
    attempt = run_attempt(llm, paths, source=args.source, years=args.years)
    print(json.dumps({k: attempt.get(k) for k in ("id", "roles", "plan", "outcome", "reason", "gate", "cost_usd")},
                     indent=2, default=str))
    # a protected-file change is a hard failure so the workflow does not commit anything
    return 2 if attempt["outcome"] == "protected_change" else 0


if __name__ == "__main__":
    raise SystemExit(main())
