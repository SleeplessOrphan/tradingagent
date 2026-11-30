"""Phase 2: one attempt of the recursive self-improvement loop.

    planner (ideas) -> coder (challenger code: forecast AND strategy) -> automatic checks
        -> backtest vs champion -> adversary (tries to break it)
        -> gate (scoring.gate across several walk-forward windows) -> promote or not

Cycles run back to back (each workflow run starts the next) until the AI budget is used. The AI models
step up a tier (cheap -> mid -> strong) every 24 hours. A promoted challenger immediately becomes the
champion, so every cycle is judged against the best model found so far. The model that actually trades
follows the champion (a few switches a day at most).

Every attempt is appended to scores/attempts.jsonl, whatever happens, so the planner learns from
failures as well as successes. Run by .github/workflows/improve.yml.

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
from .history import (Paths, add_spend, ai_caps, append_attempt, budget_status, month_spend, now, read_attempts,
                      read_champions,
                      record_champion)
from .history import current_tier
from .llm import LLM, FakeLLM, LLMError, charged_cost, worst_case_cost
from .settings import IDEAS_PER_CYCLE, TIER_NAMES, VARIANTS_PER_IDEA, assignments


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
        out["gate_checks_failed"] = [k for k, ok in (g.get("checks") or {}).items()
                                     if ok in (False, "False") and "holdout" not in k]  # holdout stays hidden
        if g.get("challenger_dev_score") is not None and g.get("champion_dev_score") is not None:
            out["dev_score_vs_champion"] = round(g["challenger_dev_score"] - g["champion_dev_score"], 4)
    if adv:
        out["adversary"] = {"verdict": adv.get("verdict"), "lookahead_risk": adv.get("lookahead_risk"),
                            "overfitting_risk": adv.get("overfitting_risk")}
    if a.get("outcome") in ("build_failed", "check_failed", "lookahead_detected", "error", "planner_failed"):
        out["reason"] = a.get("reason")
    if m.get("challenger"):
        c = m["challenger"]
        out["dev_score"] = c.get("dev_score")
        out["dev_windows"] = _dev_windows(c)
        out["strategy_changes"] = _strategy_changes(c.get("strategy"))
    return out


def _dev_windows(res: dict) -> list[dict]:
    """Per-window results WITHOUT the holdout window."""
    return [{k: w.get(k) for k in ("window", "score", "total_return", "max_drawdown", "trades")}
            for w in (res or {}).get("windows") or [] if not w.get("holdout")]


def _strategy_changes(strategy: dict | None) -> dict:
    from dataclasses import asdict

    from ..config import STRATEGY

    base = asdict(STRATEGY)
    return {k: v for k, v in (strategy or {}).items() if base.get(k) != v}


def planner_context(paths: Paths, champ_key: str) -> dict:
    """Everything the planner sees. Deliberately NO holdout-window numbers: ideas chosen by looking at
    the holdout would quietly fit it. The planner works from the other walk-forward windows and live trading."""
    champ_file = SCORE_DIR / "champion.json"
    champ = json.loads(champ_file.read_text()) if champ_file.exists() else {}
    comp_file = SCORE_DIR / "comparison.json"
    comp = json.loads(comp_file.read_text()) if comp_file.exists() else {}
    attempts = read_attempts(paths)
    last = next((a for a in reversed(attempts) if (a.get("metrics") or {}).get("champion")), None)
    champ_res = (last or {}).get("metrics", {}).get("champion") or champ
    return {
        "note": "Holdout-window results are hidden from you on purpose. Window scores below are the "
                "walk-forward windows before the holdout (dev windows).",
        "champion": {"model_key": champ_key, "version": champ.get("champion"),
                     "dev_score": champ_res.get("dev_score"), "dev_windows": _dev_windows(champ_res),
                     "strategy_changes_from_default": _strategy_changes(champ_res.get("strategy"))},
        "base_models": {k: {"dev_score": r.get("dev_score"), "dev_windows": _dev_windows(r)}
                        for k, r in (comp.get("results") or {}).items()},
        "past_attempts": [_feedback(a) for a in attempts[-25:]],
        "challengers_judged_since_last_promotion": judged_since_promotion(attempts),
        "live": live_summary(),
        "live_vs_backtest": _live_check(),
        "what_works": _what_works(paths),
        "promising_but_rejected": _promising(paths),
        "human_analysis_of_weak_spots": _notes(paths),
        "suggested_ideas": _suggested(paths),
        "symbol_groups": _groups(),
    }


def _champion_code(champ_file) -> str | None:
    try:
        return Path(champ_file).read_text()[:8000] if champ_file else None
    except OSError:
        return None


def _what_works(paths: Paths) -> list[dict]:
    """Each promotion so far, oldest first: the change and what it did to the score (from champion_history.json)."""
    f = paths.scores / "champion_history.json"
    try:
        hist = json.loads(f.read_text())
    except (OSError, ValueError):
        return []
    hist = hist.get("history", hist) if isinstance(hist, dict) else hist
    out = []
    for h in hist or []:
        if not isinstance(h, dict):
            continue
        out.append({k: h.get(k) for k in ("version", "model_key", "change", "promoted_at") if h.get(k)})  # no holdout numbers
    return out[-12:]


def _notes(paths: Paths) -> str | None:
    """Kirsten's / Claude's written analysis of the champion (scores/analysis_notes.md), if any."""
    f = paths.scores / "analysis_notes.md"
    return f.read_text()[:6000] if f.exists() else None


def _suggested(paths: Paths) -> str | None:
    """Ideas Kirsten asked the loop to try (scores/suggested_ideas.md, hand-written), if any."""
    f = paths.scores / "suggested_ideas.md"
    return f.read_text()[:4000] if f.exists() else None


def _promising(paths: Paths):
    try:
        from .report import for_planner

        return for_planner(paths)
    except Exception as e:  # informational only
        return {"error": str(e)[:200]}


def _groups():
    try:
        from ..groups import for_planner

        return for_planner()
    except Exception as e:  # informational only
        return {"error": str(e)[:200]}


def _live_check():
    try:
        from ..live_check import build

        return build()["summary"]
    except Exception as e:  # informational only
        return {"error": str(e)[:200]}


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
    """Evaluate in the keyless sandbox. Real option prices the sandbox could not look up (a new expiry window or
    strike) are downloaded here, where the Alpaca keys are, and the evaluation runs again, so the gate never
    judges on estimated prices by accident (Kirsten, 2026-11-29: "No model will be promoted on estimated prices ever")."""
    res = _evaluate_once(code_file, key, champ_key, prices_file, out_dir, years, champ_file)
    fills = []
    for _ in range(IMPROVE.real_fetch_passes):
        wanted = res.get("wanted") or []
        if not wanted or res.get("error") or res.get("failed_check"):
            break
        from ..real_options import fill_wanted
        f = fill_wanted(wanted, replace(BACKTEST, years=years) if years else BACKTEST)
        fills.append({k: v for k, v in f.items() if k != "errors"} | {"errors": (f.get("errors") or [])[:3]})
        if f.get("error") or not f.get("calls"):
            break       # no keys, or nothing new to download: evaluating again would give the same answer
        res = _evaluate_once(code_file, key, champ_key, prices_file, out_dir, years, champ_file)
    if fills:
        res["real_fetch"] = fills
    return res


def _evaluate_once(code_file: Path, key: str, champ_key: str, prices_file: Path, out_dir: Path,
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


def real_years(prices: dict) -> float | None:
    """Length (in years of 252 trading days) of the replay that starts on the first day with real option prices,
    so that run_backtest's window (the last int(252 * years) days) begins exactly on BACKTEST.real_prices_from."""
    import pandas as pd

    spy = prices.get("SPY")
    if spy is None or not len(spy):
        return None
    n = int((spy.index >= pd.Timestamp(BACKTEST.real_prices_from)).sum())
    return round((n + 0.5) / 252, 4) if n > 252 else None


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


def export_champion_backtest(result_dir: Path, role: str, paths: Paths, prices: dict | None = None) -> None:
    """Keep the current champion's latest backtest (equity, trades, forecasts) in scores/champion_backtest/,
    so live paper trading can be checked against it (agent.live_check)."""
    import shutil

    out = paths.scores / "champion_backtest"
    out.mkdir(parents=True, exist_ok=True)
    for kind in ("equity", "trades", "forecasts"):
        src = result_dir / f"{role}_{kind}.csv"
        if src.exists():
            shutil.copyfile(src, out / f"{kind}.csv")
    if prices:
        write_benchmark(out, prices)


def write_benchmark(out: Path, prices: dict) -> None:
    """Real-world yardsticks over the same days as the champion's backtest: $100,000 put into SPY and held,
    and $100,000 left in cash earning the risk-free rate."""
    import pandas as pd

    eq_file = out / "equity.csv"
    if "SPY" not in prices or not eq_file.exists():
        return
    dates = pd.to_datetime(pd.read_csv(eq_file)["date"])
    spy = prices["SPY"]["close"].reindex(dates, method="ffill")
    if spy.isna().all():
        return
    spy = spy.bfill()
    years = (dates - dates.iloc[0]).dt.days / 365.0
    pd.DataFrame({"date": dates.dt.strftime("%Y-%m-%d"),
                  "spy_buy_and_hold": (100_000 * spy / spy.iloc[0]).round(2).values,
                  "cash": (100_000 * (1 + BACKTEST.risk_free_rate) ** years).round(2).values}).to_csv(
        out / "benchmark.csv", index=False)


def refresh_structures(paths: Paths, prices_file: Path, years: float | None, force: bool = False,
                       max_age_hours: float = 6.0) -> None:
    """Backtest the champion with debit spreads, credit spreads and single options side by side
    (scores/champion_backtest/structures.json). Runs in the sandboxed subprocess; refreshed after a
    promotion or every few hours. No AI calls."""
    out = paths.scores / "champion_backtest" / "structures.json"
    if out.exists() and not force:
        age_h = (now().timestamp() - out.stat().st_mtime) / 3600
        if age_h < max_age_hours:
            try:
                if json.loads(out.read_text()).get("model_key") == current_champion(paths)[0]:
                    return
            except ValueError:
                pass
    key, file = current_champion(paths)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "agent.improve.evaluate", "--challenger-file", "-", "--key", key,
           "--champion-key", key, "--prices", str(prices_file), "--out", str(out), "--structures"]
    if years:
        cmd += ["--years", str(years)]
    if file:
        cmd += ["--champion-file", str(file)]
    try:
        subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(), capture_output=True, text=True,
                       timeout=IMPROVE.eval_timeout_seconds)
    except subprocess.TimeoutExpired:
        print("structure comparison timed out")


def judged_since_promotion(attempts: list[dict]) -> int:
    """Challengers that reached the gate since the last promotion (how often the locked period was reused)."""
    n = 0
    for a in reversed(attempts):
        if a.get("outcome") == "promoted":
            break
        if a.get("gate") is not None:
            n += 1
    return n


# ----------------------------------------------------------------------------- one cycle
def extract_codes(text: str, limit: int) -> list[str]:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    codes = [b.strip() + "\n" for b in blocks if "class Challenger" in b]
    return codes[:limit] or [extract_code(text)]


def parse_ideas(text: str, limit: int) -> list[dict]:
    obj = parse_json(text)
    ideas = obj.get("ideas") if isinstance(obj.get("ideas"), list) else [obj]
    ideas = [i for i in ideas if isinstance(i, dict) and i.get("title") and i.get("spec")]
    if not ideas:
        raise ValueError("no usable idea")
    return [{k: i.get(k) for k in ("title", "change_type", "rationale", "spec")} for i in ideas[:limit]]


def _prelock(ev: dict) -> float:
    """Selection score: mean over the walk-forward windows BEFORE the holdout."""
    d = (ev.get("challenger") or {}).get("dev_score")
    return d if d is not None else -9.0


def _fail_outcome(variants: list[dict]) -> tuple[str, str]:
    kinds = [v.get("failed") for v in variants]
    for kind, outcome in (("lookahead", "lookahead_detected"), ("determinism", "check_failed")):
        if kind in kinds:
            v = variants[kinds.index(kind)]
            return outcome, v["detail"]
    return "build_failed", (variants[-1].get("detail") or "no variant built") if variants else "no code"


def build_idea(attempt: dict, ask, champ_key: str, champ_file, prices_file: Path, paths: Paths,
               years: float | None) -> dict | None:
    """Coder writes VARIANTS_PER_IDEA versions; every one is checked and backtested. Returns the best
    evaluation by dev-window score (the holdout window is not used to choose), or None if none survived."""
    key = attempt["challenger_key"]
    feedback, tried = None, []
    for rnd in range(1, IMPROVE.max_coder_rounds + 1):
        attempt["coder_rounds"] = rnd
        codes = extract_codes(ask("coder", prompts.CODER_SYSTEM,
                                  prompts.coder_prompt(attempt["plan"], feedback, VARIANTS_PER_IDEA,
                                                       _champion_code(champ_file))),
                              VARIANTS_PER_IDEA)
        good = []
        for j, code in enumerate(codes, 1):
            vkey = f"{key}_v{len(tried) + 1}"
            paths.code_dir.mkdir(parents=True, exist_ok=True)
            code_file = paths.code_dir / f"{vkey}.py"
            code_file.write_text(code)
            v = {"key": vkey, "round": rnd}
            problems = guards.static_check(code)
            if problems:
                v.update(failed="static", detail="Static check failed: " + "; ".join(problems))
            else:
                ev = run_evaluation(code_file, vkey, champ_key, prices_file,
                                    paths.results_dir / attempt["id"] / vkey, years, champ_file)
                v["checks"] = ev.get("checks", {})
                if ev.get("error"):
                    v.update(failed="error", detail=f"Evaluation error: {ev['error']}\n{ev.get('traceback', '')[-800:]}")
                elif ev.get("failed_check"):
                    v.update(failed=ev["failed_check"], detail=ev["checks"][ev["failed_check"]]["detail"])
                else:
                    v["prelock_score"] = _prelock(ev)
                    good.append((v, code, ev))
            tried.append(v)
        if good:
            break
        feedback = "\n".join(f"- variant {t['key']}: {t['detail'][:600]}" for t in tried if t["round"] == rnd)
    attempt["variants"] = tried
    attempt["static_problems"] = [t["detail"] for t in tried if t.get("failed") == "static"]
    if not good:
        attempt["outcome"], reason = _fail_outcome(tried)
        attempt["reason"] = (reason or "")[:500]
        return None
    v, code, ev = max(good, key=lambda g: g[0]["prelock_score"])
    attempt["best_variant"] = v["key"]
    attempt["checks"] = v["checks"]
    attempt["metrics"] = {
        role: {k: ev[role].get(k) for k in ("model_key", "full", "prelock", "locked", "windows", "wf_score",
                                            "dev_score", "strategy", "locked_score", "period",
                                            "locked_test_period")}
        for role in ("champion", "challenger")
    }
    return {"attempt": attempt, "code": code, "evaluation": ev, "prelock_score": v["prelock_score"]}


def confirm_longer(rec: dict, paths: Paths, champ_key: str, champ_file, tmp: Path, source: str,
                   years: float | None) -> dict | None:
    """Second gate on the longer history (IMPROVE.confirm_years, 5 years including 2022), run only for a
    challenger that already passed on the usual 3 years. No AI calls. None = not run (quick test runs)."""
    if years or not IMPROVE.confirm_years or IMPROVE.confirm_years <= BACKTEST.years:
        return None
    from ..data import load_prices

    universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
    prices = load_prices(universe, years=IMPROVE.confirm_years + BACKTEST.warmup_years, source=source)
    pf = tmp / "prices_long.pkl"
    pf.write_bytes(pickle.dumps(prices))
    vkey = rec["best_variant"]
    ev = run_evaluation(paths.code_dir / f"{vkey}.py", vkey, champ_key, pf,
                        paths.results_dir / rec["id"] / f"{vkey}_{IMPROVE.confirm_years:g}y", IMPROVE.confirm_years,
                        champ_file)
    if ev.get("error") or ev.get("failed_check"):
        g = {"passed": False, "checks": {"long_history_ran": False}, "delta": 0.0,
             "error": (ev.get("error") or ev.get("failed_check") or "")[:300]}
    else:
        g = scoring.gate(ev["challenger"], ev["champion"], IMPROVE.gate_margin, IMPROVE.min_windows_won,
                         IMPROVE.holdout_tolerance, IMPROVE.drawdown_tolerance, IMPROVE.window_tolerance)
    rec["gate_long"] = {**g, "years": IMPROVE.confirm_years}
    return g


def multi_start(rec: dict, evaluation: dict, gate: dict, paths: Paths, champ_key: str, champ_file,
                prices_file: Path, eval_years: float | None) -> dict | None:
    """Replay the chosen challenger and the champion from several start dates (IMPROVE.multi_start_offsets,
    trading days after the first real-price day) and combine the gates (scoring.multi_start_verdict).
    Offset 0 is the evaluation already done. None = not run (no real-price replay, or a single start)."""
    offs = tuple(IMPROVE.multi_start_offsets or ())
    if not eval_years or len(offs) < 2:
        return None
    vkey = rec["best_variant"]
    starts = []
    for off in offs:
        y = round(eval_years - off / 252, 4)
        if off == 0:
            g = gate
        else:
            ev = run_evaluation(paths.code_dir / f"{vkey}.py", vkey, champ_key, prices_file,
                                paths.results_dir / rec["id"] / f"{vkey}_start{off}", y, champ_file)
            if ev.get("error") or ev.get("failed_check"):
                g = {"passed": False, "delta": 0.0, "checks": {"ran": False},
                     "error": (ev.get("error") or ev.get("failed_check") or "")[:300]}
            else:
                g = scoring.gate(ev["challenger"], ev["champion"], IMPROVE.gate_margin, IMPROVE.min_windows_won,
                                 IMPROVE.holdout_tolerance, IMPROVE.drawdown_tolerance, IMPROVE.window_tolerance,
                                 None, IMPROVE.min_real_share if IMPROVE.promote_on_real_prices_only else None,
                                 () if IMPROVE.window_blocks else ("no_window_much_worse",))
                g["challenger_return"] = ev["challenger"]["full"].get("total_return")
                g["champion_return"] = ev["champion"]["full"].get("total_return")
        if off == 0:
            g = {**g, "challenger_return": evaluation["challenger"]["full"].get("total_return"),
                 "champion_return": evaluation["champion"]["full"].get("total_return")}
        starts.append({"offset": off, "years": y, "passed": bool(g.get("passed")), "delta": g.get("delta"),
                       "failed": [k for k, ok in (g.get("checks") or {}).items() if not ok],
                       "challenger_return": g.get("challenger_return"), "champion_return": g.get("champion_return"),
                       **({"error": g["error"]} if g.get("error") else {})})
    v = scoring.multi_start_verdict(starts, IMPROVE.gate_margin, IMPROVE.multi_start_min_pass)
    rec["gate_multi"] = {**v, "detail": starts}
    return v


def loop_caps(paths: Paths = Paths()) -> tuple[float, float]:
    """(monthly, total) caps for the LOOP: the full caps minus what is left of the Judges' reserve, so the
    loop can never use the money kept for the live AI Judges. The Judges themselves use the full caps."""
    from .history import judge_spend, month_key
    held = max(IMPROVE.judge_reserve_usd - judge_spend(paths, month_key()), 0.0)   # the reserve is per month too
    monthly, total = ai_caps(paths)
    return monthly - held, total - held


def loop_budget(paths: Paths = Paths()) -> dict:
    monthly, total = loop_caps(paths)
    b = budget_status(monthly, total, paths)
    full = ai_caps(paths)[1]
    if not b["ok"] and total < full:
        b["reason"] += f" (the loop's share; ${full - total:.2f} is kept for the live AI Judges)"
    return b


def run_cycle(llm, paths: Paths = Paths(), source: str = "auto", years: float | None = None,
              prices: dict | None = None) -> list[dict]:
    """One cycle: up to IDEAS_PER_CYCLE ideas x VARIANTS_PER_IDEA variants. Only the single best candidate
    (by dev-window score) goes to the adversary and the gate, so the holdout window is used once per
    cycle however many models were built."""
    budget = loop_budget(paths)
    if not budget["ok"]:
        print("skipping cycle:", budget["reason"])
        return []
    attempts = read_attempts(paths)
    cycle_no = len({a.get("cycle") for a in attempts if a.get("cycle")}) + 1
    started = now()
    cycle_id = started.strftime("%Y-%m-%dT%H%M")
    tier = current_tier(TIER_NAMES, IMPROVE.tier_hours, loop_caps(paths)[1], paths,
                        forced=os.environ.get("IMPROVE_TIER") or None)
    roles = assignments(cycle_no, tier=tier["tier"])
    role_info = {r: {"vendor": a.vendor, "model": a.model} for r, a in roles.items()}
    records: list[dict] = []

    def new_record(plan: dict) -> dict:
        n = len(attempts) + len(records) + 1
        rec = {"id": f"{started.date().isoformat()}-{n:03d}", "number": n, "cycle": cycle_id,
               "started_at": started.isoformat(), "roles": role_info, "tier": tier["tier"], "calls": [], "plan": plan,
               "coder_rounds": 0, "static_problems": [], "checks": {}, "outcome": None, "reason": None}
        if plan.get("title"):
            rec["challenger_key"] = f"c{n:03d}_{slug(plan['title'], 26)}"
        records.append(rec)
        return rec

    current = {"rec": None}

    def ask(role: str, system: str, prompt: str):
        cap_month, cap_total = loop_caps(paths)
        b = budget_status(cap_month, cap_total, paths)
        if not b["ok"]:
            raise BudgetExceeded(b["reason"])
        worst = worst_case_cost(roles[role], system, prompt) + IMPROVE.budget_reserve_usd
        if b["spent_total"] + worst > cap_total or b["spent_month"] + worst > cap_month:
            raise BudgetExceeded(f"next {role} call could cost up to ${worst:.2f}, which would go over the loop's "
                                 f"${cap_total:.2f} share of the ${ai_caps(paths)[0]:g} monthly budget "
                                 f"(spent ${b['spent_total']:.2f}; the rest is kept for the AI Judges)")
        try:
            reply = llm.ask(roles[role], system, prompt)
        except Exception as exc:   # still billed (refusal, cut off at max_tokens): count it before giving up
            billed = charged_cost(exc)
            if billed is not None:
                add_spend(billed.vendor, role, billed.cost_usd, billed.input_tokens, billed.output_tokens, paths)
                current["rec"]["calls"].append({"role": role, "vendor": billed.vendor, "model": billed.model,
                                                "input_tokens": billed.input_tokens,
                                                "output_tokens": billed.output_tokens,
                                                "cost_usd": billed.cost_usd, "failed": str(exc)[:200]})
            raise
        add_spend(reply.vendor, role, reply.cost_usd, reply.input_tokens, reply.output_tokens, paths)
        current["rec"]["calls"].append({"role": role, "vendor": reply.vendor, "model": reply.model,
                                        "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                                        "cost_usd": reply.cost_usd})
        return reply.text

    before = guards.fingerprint()
    champ_key, champ_file = current_champion(paths)
    tmp = Path(tempfile.mkdtemp(prefix="improve_"))
    planner_calls: list = []
    try:
        # 1. planner (its cost is booked on the first idea)
        holder = {"calls": planner_calls}
        current["rec"] = holder
        text = ask("planner", prompts.PLANNER_SYSTEM, prompts.planner_prompt(planner_context(paths, champ_key)))
        try:
            ideas = parse_ideas(text, IDEAS_PER_CYCLE)
        except Exception:
            rec = new_record({})
            rec["calls"] = planner_calls
            rec.update(outcome="planner_failed", reason="planner reply had no usable idea", planner_reply=text[:2000])
            return records

        if prices is None:
            from ..data import load_prices
            bt = replace(BACKTEST, years=years) if years else BACKTEST
            universe = tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE))
            prices = load_prices(universe, years=bt.years + bt.warmup_years, source=source)
        from ..events import prefetch_earnings
        prefetch_earnings(list(prices))
        prices_file = tmp / "prices.pkl"
        prices_file.write_bytes(pickle.dumps(prices))
        # the gate replays only the stretch with real option prices (from BACKTEST.real_prices_from), unless a
        # shorter quick-check run was asked for
        eval_years = years or (real_years(prices) if IMPROVE.promote_on_real_prices_only else None)

        # 2. coder: variants of every idea, all checked and backtested
        candidates = []
        for k, plan in enumerate(ideas):
            rec = new_record(plan)
            rec["champion_key"] = champ_key
            if k == 0:
                rec["calls"] = planner_calls
            current["rec"] = rec
            cand = build_idea(rec, ask, champ_key, champ_file, prices_file, paths, eval_years)
            if cand:
                candidates.append(cand)
        if not candidates:
            return records

        # 3. pick ONE candidate by dev-window score; the others are logged as not selected
        best = max(candidates, key=lambda c: c["prelock_score"])
        for c in candidates:
            if c is not best:
                c["attempt"].update(outcome="not_selected",
                                    reason="another idea this cycle scored higher on the dev windows")
        rec, code, evaluation = best["attempt"], best["code"], best["evaluation"]
        current["rec"] = rec

        # 4. protected files must be untouched
        diff = guards.changed(before, guards.fingerprint())
        rec["protected_changed"] = diff

        # 5. adversary
        try:
            review = parse_json(ask("adversary", prompts.ADVERSARY_SYSTEM,
                                    prompts.adversary_prompt(rec["plan"], code, evaluation, diff)))
        except (ValueError, json.JSONDecodeError):
            review = {"verdict": "reject", "issues": ["adversary reply was not valid JSON"], "summary": "unreadable"}
        rec["adversary"] = {k: review.get(k) for k in ("verdict", "lookahead_risk", "overfitting_risk",
                                                       "protected_changes", "issues", "summary")}

        # 6. gate (protected scoring code)
        gate = scoring.gate(evaluation["challenger"], evaluation["champion"], IMPROVE.gate_margin,
                            IMPROVE.min_windows_won, IMPROVE.holdout_tolerance, IMPROVE.drawdown_tolerance,
                                IMPROVE.window_tolerance, None,   # None = the default fragility checks
                            IMPROVE.min_real_share if IMPROVE.promote_on_real_prices_only else None,
                            () if IMPROVE.window_blocks else ("no_window_much_worse",))
        gate["years"] = eval_years
        rec["gate"] = gate

        if diff:
            rec.update(outcome="protected_change", reason=f"protected files changed: {diff}")
        elif str(review.get("verdict", "")).lower() != "approve":
            rec.update(outcome="rejected_by_adversary", reason=review.get("summary") or "; ".join(review.get("issues") or []))
        elif not gate["passed"] and (not gate.get("checks", {}).get("challenger_real_prices", True)
                                     or not gate.get("checks", {}).get("champion_real_prices", True)):
            failed = [k for k, ok in gate["checks"].items() if not ok]
            rec.update(outcome="failed_gate", reason=f"failed: {', '.join(failed)} (delta {gate['delta']:+.4f})")
        elif (gm := multi_start(rec, evaluation, gate, paths, champ_key, champ_file, prices_file,
                                 None if years else eval_years)) \
                is not None and not gm["passed"]:
            rec.update(outcome="failed_gate",
                       reason=f"passed from {gm['passed_starts']} of {gm['starts']} start dates (needs "
                              f"{gm['min_pass']}), average delta {gm['avg_delta']:+.4f}")
        elif gm is None and not gate["passed"]:
            failed = [k for k, ok in gate["checks"].items() if not ok]
            rec.update(outcome="failed_gate", reason=f"failed: {', '.join(failed)} (delta {gate['delta']:+.4f})")
        elif (g5 := confirm_longer(rec, paths, champ_key, champ_file, tmp, source, years)) is not None \
                and not g5["passed"] and IMPROVE.confirm_blocks:
            failed = [k for k, ok in g5["checks"].items() if not ok]
            rec.update(outcome="failed_gate",
                       reason=f"passed on {BACKTEST.years:g} years but failed on {IMPROVE.confirm_years:g} years: "
                              f"{', '.join(failed)} (delta {g5['delta']:+.4f})")
        else:  # the bar rises now; the traded model follows (models.live_key)
            key = rec["challenger_key"]
            evaluation["challenger"]["model_key"] = key
            version = promote(key, code, rec, evaluation, paths)
            weak = f"; weaker half-year flagged (worst gap {gate['worst_window_gap']:+.3f})" if gate.get("flags") else ""
            ms = (f"; passed from {gm['passed_starts']} of {gm['starts']} start dates, average delta "
                  f"{gm['avg_delta']:+.4f}") if gm else ""
            rec.update(outcome="promoted", reason=f"new champion {version} (delta {gate['delta']:+.4f}){weak}{ms}",
                       champion_version=version)
        export_champion_backtest(paths.results_dir / rec["id"] / rec["best_variant"],
                                 "challenger" if rec["outcome"] == "promoted" else "champion", paths, prices)
        refresh_structures(paths, prices_file, years, force=rec["outcome"] == "promoted")
        return records
    except BudgetExceeded as e:
        (records[-1] if records else new_record({})).update(outcome="skipped_budget", reason=str(e))
        return records
    except LLMError as e:
        rec = records[-1] if records else new_record({})
        if not rec.get("calls"):
            rec["calls"] = planner_calls
        if not rec.get("outcome"):
            rec.update(outcome="error", reason=str(e)[:500])
        return records
    finally:
        for rec in records:
            if rec.get("outcome") is None:
                rec.update(outcome="error", reason="cycle ended early")
            rec["finished_at"] = now().isoformat()
            rec["cost_usd"] = round(sum(c["cost_usd"] for c in rec["calls"]), 6)
            append_attempt(rec, paths)
        try:  # plain-English write-up + promising list, no AI cost
            from . import report
            report.sync(paths)
        except Exception as e:  # never break the loop over a report
            print("cycle report failed:", e)
        for f in tmp.glob("*"):
            f.unlink()
        tmp.rmdir()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one self-improvement cycle")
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
    records = run_cycle(llm, paths, source=args.source, years=args.years)
    print(json.dumps([{k: r.get(k) for k in ("id", "plan", "best_variant", "outcome", "reason", "gate", "cost_usd")}
                      for r in records], indent=2, default=str))
    # tell the workflow whether to start the next cycle straight away
    more = loop_budget(paths)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as fh:
            out_of_money = any(r.get("outcome") == "skipped_budget" for r in records)
            fh.write(f"continue={'true' if more['ok'] and records and not out_of_money else 'false'}\n")
    print("budget:", more)
    # a protected-file change is a hard failure so the workflow does not commit anything
    return 2 if any(r["outcome"] == "protected_change" for r in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
