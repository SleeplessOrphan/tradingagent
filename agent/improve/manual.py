"""Put human-chosen versions of the champion through the same evaluation and gate as the AI's ideas.

No AI calls. Each version is the champion's own code with a different trade structure
(debit / credit / single), so the only thing that changes is how the forecasts are traded. Every
version gets the full checks, backtest and gate against the current champion; if more than one passes,
the one with the best mean window score is promoted. Recorded in attempts.jsonl like any attempt
(planner/coder/adversary = "manual"), so it shows on the dashboard and in the cycle reports.

    python -m agent.improve.manual --structures credit,single
"""
from __future__ import annotations

import argparse
import json
import pickle
import tempfile
from dataclasses import replace
from pathlib import Path

from .. import scoring
from ..config import BACKTEST, IMPROVE, TRAIN_UNIVERSE, WATCHLIST
from . import guards
from .history import Paths, append_attempt, now, read_attempts
from .loop import (_prelock, current_champion, export_champion_backtest, promote, refresh_structures,
                   run_evaluation, slug)

TITLES = {"credit": "Champion forecasts traded as credit spreads (50% profit-take, 2x credit stop)",
          "single": "Champion forecasts traded as single bought options",
          "debit": "Champion forecasts traded as debit spreads"}


def structure_variant(code: str, structure: str) -> str:
    """The champion's code with a literal `strategy` setting the trade structure (other settings kept)."""
    return variant_code(code, {"structure": structure})


def variant_code(code: str, strategy: dict | None = None, replace_text: list | None = None) -> str:
    """The champion's code with strategy settings merged into its literal `strategy` and exact text replaced
    (each [old, new] pair must match exactly once)."""
    for old, new in replace_text or []:
        if code.count(old) != 1:
            raise ValueError(f"text to replace must occur exactly once: {old!r}")
        code = code.replace(old, new)
    if not strategy:
        return code
    import ast
    import re

    tree = ast.parse(code)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Challenger")
    for node in cls.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "strategy" for t in node.targets):
            st = ast.literal_eval(node.value)
            st.update(strategy)
            lines = code.splitlines()
            lines[node.lineno - 1:node.end_lineno] = [f"    strategy = {st!r}"]
            return "\n".join(lines) + "\n"
    return re.sub(r"^class Challenger(\(.*?\))?:\n", lambda m: m.group(0) + f"    strategy = {strategy!r}\n",
                  code, count=1, flags=re.M)


def run(variants: list, paths: Paths = Paths(), source: str = "auto", years: float | None = None,
        prices: dict | None = None) -> list[dict]:
    champ_key, champ_file = current_champion(paths)
    if champ_file is None:
        raise SystemExit(f"champion {champ_key} is a built-in model; this tool tests promoted challengers")
    base_code = champ_file.read_text()
    if prices is None:
        from ..data import load_prices
        bt = replace(BACKTEST, years=years) if years else BACKTEST
        prices = load_prices(tuple(dict.fromkeys(WATCHLIST + TRAIN_UNIVERSE)), years=bt.years + bt.warmup_years,
                             source=source)
        from ..events import prefetch_earnings
        prefetch_earnings(list(prices))
    attempts = read_attempts(paths)
    started = now()
    cycle_id = "manual-" + started.strftime("%Y-%m-%dT%H%M")
    who = {"vendor": "manual", "model": "none"}
    records, good = [], []
    with tempfile.TemporaryDirectory() as tmp:
        prices_file = Path(tmp) / "prices.pkl"
        prices_file.write_bytes(pickle.dumps(prices))
        for spec in variants:
            if isinstance(spec, str):   # a trade structure name
                spec = {"name": spec, "title": TITLES.get(spec, spec), "strategy": {"structure": spec},
                        "why": f"the champion's own forecasts, traded as {spec}"}
            st = spec["name"]
            n = len(attempts) + len(records) + 1
            title = spec.get("title") or st
            rec = {"id": f"{started.date().isoformat()}-{n:03d}", "number": n, "cycle": cycle_id,
                   "started_at": started.isoformat(), "roles": {r: who for r in ("planner", "coder", "adversary")},
                   "tier": "none (no AI)", "calls": [], "coder_rounds": 0, "static_problems": [], "checks": {},
                   "plan": {"title": title, "change_type": "strategy",
                            "rationale": f"Requested by Kirsten: {spec.get('why') or title}, judged by the normal gate."},
                   "challenger_key": f"c{n:03d}_{slug(st + ' ' + champ_key, 26)}", "outcome": None, "reason": None,
                   "adversary": {"verdict": "skipped", "summary": "manual test requested by Kirsten; no AI review"}}
            records.append(rec)
            try:
                code = variant_code(base_code, spec.get("strategy"), spec.get("replace"))
            except ValueError as e:
                rec.update(outcome="build_failed", reason=str(e)[:500])
                continue
            vkey = f"{rec['challenger_key']}_v1"
            paths.code_dir.mkdir(parents=True, exist_ok=True)
            code_file = paths.code_dir / f"{vkey}.py"
            code_file.write_text(code)
            problems = guards.static_check(code)
            v = {"key": vkey, "round": 1}
            rec["variants"] = [v]
            if problems:
                v["failed"] = "static"
                rec.update(outcome="build_failed", reason="; ".join(problems)[:500])
                continue
            ev = run_evaluation(code_file, vkey, champ_key, prices_file, paths.results_dir / rec["id"] / vkey,
                                years, champ_file)
            v["checks"] = ev.get("checks", {})
            if ev.get("error") or ev.get("failed_check"):
                v["failed"] = ev.get("failed_check") or "error"
                rec.update(outcome="check_failed" if ev.get("failed_check") else "error",
                           reason=str(ev.get("error") or ev["checks"][ev["failed_check"]]["detail"])[:500])
                continue
            v["prelock_score"] = _prelock(ev)
            rec["best_variant"], rec["checks"] = vkey, v["checks"]
            rec["metrics"] = {role: {k: ev[role].get(k) for k in (
                "model_key", "full", "prelock", "locked", "windows", "wf_score", "dev_score", "strategy",
                "locked_score", "period", "locked_test_period")} for role in ("champion", "challenger")}
            gate = scoring.gate(ev["challenger"], ev["champion"], IMPROVE.gate_margin, IMPROVE.min_windows_won,
                                IMPROVE.holdout_tolerance, IMPROVE.drawdown_tolerance,
                                IMPROVE.window_tolerance)
            rec["gate"] = gate
            if gate["passed"]:
                good.append((rec, code, ev))
            else:
                failed = [k for k, ok in gate["checks"].items() if not ok]
                rec.update(outcome="failed_gate", reason=f"failed: {', '.join(failed)} (delta {gate['delta']:+.4f})")
        if good:
            rec, code, ev = max(good, key=lambda g: g[2]["challenger"].get("wf_score") or -9)
            for r, _, _ in good:
                if r is not rec:
                    r.update(outcome="not_selected", reason="passed the gate, but another structure scored higher")
            key = rec["challenger_key"]
            ev["challenger"]["model_key"] = key
            version = promote(key, code, rec, ev, paths)
            rec.update(outcome="promoted", reason=f"new champion {version} (delta {rec['gate']['delta']:+.4f})",
                       champion_version=version)
            export_champion_backtest(paths.results_dir / rec["id"] / rec["best_variant"], "challenger", paths, prices)
            refresh_structures(paths, prices_file, years, force=True)
    for rec in records:
        rec["finished_at"] = now().isoformat()
        rec["cost_usd"] = 0.0
        append_attempt(rec, paths)
    try:
        from . import report
        report.sync(paths)
    except Exception as e:
        print("report failed:", e)
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gate the champion traded with other structures (no AI)")
    ap.add_argument("--structures", default="credit,single")
    ap.add_argument("--spec", default=None, help="JSON file: list of {name, title, why, strategy, replace}")
    ap.add_argument("--source", default="auto")
    ap.add_argument("--years", type=float, default=None)
    a = ap.parse_args(argv)
    variants = (json.loads(Path(a.spec).read_text()) if a.spec else
                [s.strip() for s in a.structures.split(",") if s.strip()])
    recs = run(variants, source=a.source, years=a.years)
    for r in recs:
        g = r.get("gate") or {}
        print(json.dumps({"structure": r["challenger_key"], "outcome": r["outcome"], "reason": r["reason"],
                          "checks": g.get("checks"), "challenger_score": g.get("challenger_score"),
                          "champion_score": g.get("champion_score"), "windows_won": g.get("windows_won"),
                          "full": (r.get("metrics") or {}).get("challenger", {}).get("full")}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
