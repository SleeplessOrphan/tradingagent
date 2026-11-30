import json
from dataclasses import replace
import pandas as pd
import pytest

from agent import config, dashboard, scoring
from agent.data import synthetic_prices
from agent.improve import guards, history, loop, settings
from agent.improve.llm import FAKE_CHALLENGER, FakeLLM
from agent.model import build_dataset
from agent.models import challengers

LEAKY = FAKE_CHALLENGER.replace(
    'train = data.dropna(subset=["y"])\n        if as_of is not None:\n            train = train[train["label_date"] <= as_of]',
    'train = data.dropna(subset=["y"])')


def _cls(code, tmp_path, key="c001_test"):
    f = tmp_path / f"{key}.py"
    f.write_text(code)
    return challengers.load_file(f, key)


# ----------------------------------------------------------------------------- static guard
def test_static_check_accepts_a_clean_challenger():
    assert guards.static_check(FAKE_CHALLENGER) == []


@pytest.mark.parametrize("bad, expect", [
    ("import os\n", "import not allowed: os"),
    ("import requests\n", "import not allowed: requests"),
    ("from pathlib import Path\n", "import not allowed: pathlib"),
    ("x = open('agent/scoring.py').read()\n", "name not allowed: open"),
    ("eval('1')\n", "name not allowed: eval"),
])
def test_static_check_blocks_file_network_and_dynamic_code(bad, expect):
    problems = guards.static_check(bad + FAKE_CHALLENGER)
    assert any(expect in p for p in problems), problems


def test_static_check_needs_the_interface():
    assert "no top-level class named Challenger" in guards.static_check("class Model:\n    pass\n")
    code = FAKE_CHALLENGER.replace("def forecast", "def predict_many")
    assert "Challenger is missing forecast()" in guards.static_check(code)


# ----------------------------------------------------------------------------- runtime guards
@pytest.fixture(scope="module")
def data():
    return build_dataset(synthetic_prices(["SPY", "QQQ", "AAPL"], years=3), horizon=5)


def test_lookahead_check_passes_honest_model_and_catches_leaky_one(data, tmp_path):
    as_of = sorted(data["date"].unique())[len(data["date"].unique()) // 2]
    assert guards.lookahead_check(_cls(FAKE_CHALLENGER, tmp_path), data, as_of) is None
    assert guards.determinism_check(_cls(FAKE_CHALLENGER, tmp_path), data, as_of) is None
    problem = guards.lookahead_check(_cls(LEAKY, tmp_path, "c002_leaky"), data, as_of)
    assert problem and problem.startswith("look-ahead")


def test_protected_fingerprint_detects_edits(tmp_path):
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "CODEOWNERS").write_text("/agent/scoring.py @x\n/tests/ @x\n")
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "scoring.py").write_text("a")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "t.py").write_text("b")
    before = guards.fingerprint(tmp_path)
    assert set(before) == {"agent/scoring.py", "tests/t.py"}
    (tmp_path / "agent" / "scoring.py").write_text("changed")
    assert guards.changed(before, guards.fingerprint(tmp_path)) == ["agent/scoring.py"]


def test_real_protected_paths_cover_scoring_risk_config_and_tests():
    rel = {str(p.relative_to(config.ROOT)) for p in guards.protected_paths()}
    for f in ("agent/scoring.py", "agent/risk.py", "agent/config.py", "agent/improve/loop.py",
              "tests/test_improve.py", ".github/CODEOWNERS"):
        assert f in rel


# ----------------------------------------------------------------------------- gate and roles
def _m(ret, dd, trades=5):
    return {"total_return": ret, "max_drawdown": dd, "trades": trades}


def _res(scores, dd=-0.05, trades=10):
    w = [{"window": i + 1, "score": x, "holdout": i == len(scores) - 1} for i, x in enumerate(scores)]
    return {"windows": w, "full": {"max_drawdown": dd, "trades": trades}}


def _gate(c, k):
    return scoring.gate(c, k, 0.002, 3, 0.01, 0.01)


def test_gate_across_walk_forward_windows():
    champ = _res([0.00, 0.01, -0.01, 0.00, 0.01, 0.00])
    better = _res([0.01, 0.02, 0.00, 0.01, 0.01, 0.00])
    g = _gate(better, champ)
    assert g["passed"] and g["windows_won"] == 4 and g["delta"] > 0
    tiny = _res([0.001, 0.011, -0.009, 0.000, 0.010, 0.000])
    assert not _gate(tiny, champ)["checks"]["beats_by_margin"]
    lucky = _res([0.10, 0.00, -0.02, -0.01, 0.00, 0.00])          # one big window carries the mean
    assert not _gate(lucky, champ)["checks"]["wins_enough_windows"]
    holdout_flop = _res([0.03, 0.03, 0.02, 0.02, 0.03, -0.03])
    assert not _gate(holdout_flop, champ)["checks"]["holdout_not_worse"]
    deeper = _res([0.01, 0.02, 0.00, 0.01, 0.01, 0.00], dd=-0.07)
    assert not _gate(deeper, champ)["checks"]["drawdown_not_bigger"]
    idle = _res([0.01, 0.02, 0.00, 0.01, 0.01, 0.00], trades=0)
    assert not _gate(idle, champ)["checks"]["has_trades"]
    assert all(isinstance(v, bool) for v in g["checks"].values())


def test_gate_no_backsliding_in_any_window():
    champ = _res([0.05, 0.20, 0.00, -0.02, -0.03, 0.00])
    trade_off = _res([0.01, 0.13, 0.03, 0.05, 0.10, 0.05])   # better on average, much worse early on
    g = scoring.gate(trade_off, champ, 0.002, 3, 0.01, 0.03, 0.03)
    assert g["checks"]["beats_by_margin"] and not g["checks"]["no_window_much_worse"] and not g["passed"]
    assert g["worst_window_gap"] == -0.07
    keeps = _res([0.05, 0.19, 0.03, 0.05, 0.10, 0.05])       # holds the early gains too
    assert scoring.gate(keeps, champ, 0.002, 3, 0.01, 0.03, 0.03)["passed"]
    assert "no_window_much_worse" not in _gate(trade_off, champ)["checks"]   # rule is opt-in for old callers


def test_drawdown_brake_cuts_size_until_recovery():
    from dataclasses import replace
    from agent.config import STRATEGY
    from agent.strategy import drawdown_from, resolve, risk_fraction
    p, problems = resolve({"dd_brake_pct": 0.05, "dd_brake_size": 0.5})
    assert not problems and p.dd_brake_pct == 0.05
    assert risk_fraction(0.7, p, drawdown_from(100_000, 97_000)) == p.risk_per_trade_pct
    assert risk_fraction(0.7, p, drawdown_from(100_000, 94_000)) == p.risk_per_trade_pct * 0.5
    assert risk_fraction(0.7, replace(STRATEGY), 0.5) == STRATEGY.risk_per_trade_pct   # off by default
    assert drawdown_from(None, 1.0) == 0.0
    from agent.strategy import peak_and_bounce
    q, _ = resolve({"dd_brake_pct": 0.05, "dd_brake_size": 0.5, "dd_brake_release": 0.02})
    dd, b = peak_and_bounce([100, 110, 100, 98], 101)      # 8% below the peak, 3% off the low
    assert round(dd, 3) == 0.082 and round(b, 3) == 0.031
    assert risk_fraction(0.7, q, dd, b) == q.risk_per_trade_pct          # released early
    assert risk_fraction(0.7, q, dd, 0.01) == q.risk_per_trade_pct * 0.5  # still braked


def test_roles_default_override_and_rotation():
    a = settings.assignments(1, env={})
    assert (a["planner"].vendor, a["coder"].vendor, a["adversary"].vendor) == ("google", "anthropic", "openai")
    a = settings.assignments(1, env={"IMPROVE_ROLES": "planner=openai,coder=google,adversary=anthropic"})
    assert a["coder"].vendor == "google"
    seen = set()
    for n in range(1, 4):
        r = settings.assignments(n, env={"IMPROVE_ROTATE": "1"})
        assert r["coder"].vendor != r["adversary"].vendor
        seen.add(r["coder"].vendor)
    assert seen == {"google", "anthropic", "openai"}
    with pytest.raises(ValueError):
        settings.parse_roles("coder=openai,adversary=openai")


# ----------------------------------------------------------------------------- the loop end to end
@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    scores, chal = tmp_path / "scores", tmp_path / "challengers"
    scores.mkdir()
    chal.mkdir()
    monkeypatch.setattr(config, "SCORE_DIR", scores)
    monkeypatch.setattr(loop, "SCORE_DIR", scores)
    monkeypatch.setattr(scoring, "SCORE_DIR", scores)
    monkeypatch.setattr(challengers, "DIR", chal)
    monkeypatch.delenv("IMPROVE_ROTATE", raising=False)
    monkeypatch.delenv("IMPROVE_ROLES", raising=False)
    return history.Paths(scores=scores, challengers=chal)


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(["SPY", "QQQ", "AAPL"], years=2.5)


def run1(llm, paths, **kw):
    records = loop.run_cycle(llm, paths, **kw)
    assert len(records) == 1, records
    return records[0]


def test_loop_promotes_and_every_pass_raises_the_bar(sandbox, prices, monkeypatch):
    # the synthetic challenger is not genuinely better, so let the gate pass to test promotion
    real_gate = scoring.gate
    monkeypatch.setattr(loop.scoring, "gate", lambda *a: {**real_gate(*a), "passed": True})
    a1 = run1(FakeLLM(), sandbox, years=1.0, prices=prices)
    assert a1["outcome"] == "promoted", a1["reason"]
    key = a1["challenger_key"]
    assert (sandbox.challengers / f"{key}.py").exists()
    assert json.loads((sandbox.challengers / "index.json").read_text())[key]["version"] == "v2"
    assert json.loads((sandbox.scores / "champion.json").read_text())["model_key"] == key
    assert [c["version"] for c in history.read_champions(sandbox)] == ["v1", "v2"]
    assert challengers.is_promoted(key)                      # the daily run can now load it

    a2 = run1(FakeLLM(), sandbox, years=1.0, prices=prices)
    assert a2["champion_key"] == key                         # evaluated against the new champion
    assert a2["outcome"] == "promoted"                       # the bar can rise again the same day
    assert [c["version"] for c in history.read_champions(sandbox)] == ["v1", "v2", "v3"]

    log = history.read_attempts(sandbox)
    assert [a["outcome"] for a in log] == ["promoted", "promoted"]
    assert all(a["cost_usd"] > 0 and len(a["calls"]) == 3 for a in log)
    spend = history.read_spend(sandbox)[history.month_key()]
    assert set(spend["by_role"]) == {"planner", "coder", "adversary"}

    page = dashboard.build(sandbox.scores / "docs", paths=sandbox, score_dir=sandbox.scores)
    data = json.loads((page.parent / "data.json").read_text())
    assert data["leaderboard"][0]["key"] in (key, a2["challenger_key"], "logreg")
    assert {r["status"] for r in data["leaderboard"]} >= {"champion", "former champion"}
    assert data["stats"]["funnel"] == {"proposed": 2, "built": 2, "approved": 2, "passed_gate": 2, "promoted": 2}
    assert "Trading agent scoreboard" in page.read_text() and "/*__DATA__*/" not in page.read_text()


def test_loop_logs_lookahead_and_adversary_rejections(sandbox, prices):
    leaky = FakeLLM({"planner": ['{"title": "Use all labels", "spec": "x"}'],
                     "coder": ["```python\n" + LEAKY + "```"], "adversary": ['{"verdict": "approve"}']})
    a = run1(leaky, sandbox, years=1.0, prices=prices)
    assert a["outcome"] == "lookahead_detected"
    assert a["coder_rounds"] == config.IMPROVE.max_coder_rounds   # got one repair attempt
    assert not challengers.is_promoted(a["challenger_key"])

    reject = FakeLLM({**FakeLLM().script, "adversary": ['{"verdict": "reject", "summary": "overfit"}']})
    b = run1(reject, sandbox, years=1.0, prices=prices)
    assert b["outcome"] == "rejected_by_adversary" and b["reason"] == "overfit"
    assert len(history.read_attempts(sandbox)) == 2


def test_static_failure_gets_one_repair_round(sandbox, prices):
    llm = FakeLLM({**FakeLLM().script, "coder": ["```python\nimport os\n" + FAKE_CHALLENGER + "```",
                                                 "```python\n" + FAKE_CHALLENGER + "```"]})
    a = run1(llm, sandbox, years=1.0, prices=prices)
    assert a["coder_rounds"] == 2 and a["outcome"] in ("failed_gate", "promoted")


def test_budget_cap_stops_ai_calls_and_a_new_month_starts_fresh(sandbox, prices):
    # Kirsten, 30 Nov 2026: a $25 budget each month from December (November raised to $50); the loop keeps
    # running into a new month instead of stopping for good.
    history.add_spend("openai", "adversary", history.month_cap(), 1, 1, sandbox)
    llm = FakeLLM()
    assert loop.run_cycle(llm, sandbox, years=1.0, prices=prices) == [] and llm.calls == []
    # move that spend to last month: this month's budget is fresh again
    s = history.read_spend(sandbox)
    s["2000-01"] = s.pop(history.month_key())
    sandbox.spend.write_text(json.dumps(s))
    st = history.budget_status(*history.ai_caps(sandbox), sandbox)
    assert st["ok"]


def test_monthly_caps():
    assert history.month_cap("2026-11") == 50.0
    assert history.month_cap("2026-12") == 25.0 == history.month_cap("2027-03")


def test_cycle_tries_several_ideas_and_variants_but_gates_one(sandbox, prices):
    weak = FAKE_CHALLENGER.replace("C=0.05", "C=0.001")
    strong = FAKE_CHALLENGER.replace("C=0.05", "C=5.0")
    ideas = json.dumps({"ideas": [{"title": "Idea one", "spec": "a"}, {"title": "Idea two", "spec": "b"},
                                  {"title": "Idea three", "spec": "c"}, {"title": "Idea four", "spec": "d"}]})
    code3 = "".join(f"```python\n{c}```\n" for c in (FAKE_CHALLENGER, weak, strong))
    llm = FakeLLM({"planner": [ideas], "coder": [code3, code3, "```python\nimport os\n" + FAKE_CHALLENGER + "```"],
                   "adversary": ['{"verdict": "reject", "summary": "no"}']})
    recs = loop.run_cycle(llm, sandbox, years=1.0, prices=prices)
    assert len(recs) == 3                                         # at most 3 ideas per cycle
    assert len(recs[0]["variants"]) == 3                          # 3 variants of the first idea
    assert sum(1 for r in recs if r.get("adversary")) == 1        # only one candidate is judged
    assert sum(1 for r in recs if r.get("gate")) == 1
    assert sum(1 for r in recs if r["outcome"] == "not_selected") == 1
    assert recs[2]["outcome"] == "build_failed" and recs[2]["coder_rounds"] == 2   # repair round used
    built = [r for r in recs if r.get("best_variant")]
    chosen = next(r for r in recs if r.get("gate"))
    assert chosen["metrics"]["challenger"]["dev_score"] is not None
    assert all(chosen["metrics"]["challenger"]["dev_score"] >= r["metrics"]["challenger"]["dev_score"]
               for r in built)
    assert sum(1 for c in llm.calls if c[0] == "planner") == 1
    assert sum(r["cost_usd"] for r in recs) > 0


def test_judged_since_promotion():
    attempts = [{"outcome": "failed_gate", "gate": {}}, {"outcome": "promoted", "gate": {}},
                {"outcome": "failed_gate", "gate": {}}, {"outcome": "build_failed"},
                {"outcome": "rejected_by_adversary", "gate": {}}]
    assert loop.judged_since_promotion(attempts) == 2


def test_backtest_reports_walk_forward_windows(prices):
    from agent.backtest import run_backtest
    res = run_backtest(prices, bt=replace(config.BACKTEST, years=1.0), windows=4)
    w = res["windows"]
    assert len(w) == 4 and w[-1]["holdout"] and not any(x["holdout"] for x in w[:-1])
    assert res["locked_test_period"][0] == w[-1]["start"]
    assert res["dev_score"] == round(sum(x["score"] for x in w[:-1]) / 3, 6)
    assert res["strategy"]["structure"] == "debit"


def test_live_model_switches_at_most_n_times_a_day(monkeypatch, tmp_path):
    from datetime import date
    from agent import models
    monkeypatch.setattr(config, "IMPROVE", replace(config.IMPROVE, max_live_switches_per_day=1))
    champ = ["logreg"]
    monkeypatch.setattr(models, "champion_key", lambda: champ[0])
    d1, d2 = date(2026, 12, 1), date(2026, 12, 2)
    assert models.live_key(d1, tmp_path) == "logreg"
    champ[0] = "lightgbm"
    assert models.live_key(d1, tmp_path) == "lightgbm"   # first switch of the day
    champ[0] = "tft"
    assert models.live_key(d1, tmp_path) == "lightgbm"   # second change waits
    assert models.live_key(d2, tmp_path) == "tft"        # picked up the next day


def test_planner_never_sees_locked_period_numbers(sandbox, prices, monkeypatch):
    real_gate = scoring.gate
    monkeypatch.setattr(loop.scoring, "gate", lambda *a: {**real_gate(*a), "passed": False})
    run1(FakeLLM(), sandbox, years=1.0, prices=prices)
    ctx = json.dumps(loop.planner_context(sandbox, "logreg"))
    assert '"locked' not in ctx and "delta" not in ctx and "gate_checks_failed" in ctx
    assert '"holdout"' not in ctx and "dev_windows" in ctx


def test_model_tiers_step_up_every_24h_or_when_their_share_is_spent(sandbox):
    from datetime import datetime, timedelta, timezone
    t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    names = settings.TIER_NAMES
    assert history.current_tier(names, 24, 25.0, sandbox, t=t0)["tier"] == "cheap"
    history.add_spend("google", "planner", 9.0, 1, 1, sandbox)        # cheap day spends $9
    assert history.current_tier(names, 24, 25.0, sandbox, t=t0 + timedelta(hours=23))["tier"] == "cheap"
    mid = history.current_tier(names, 24, 25.0, sandbox, t=t0 + timedelta(hours=24))
    assert mid["tier"] == "mid" and mid["share_usd"] == 8.0                     # half of the $16 left
    history.add_spend("anthropic", "coder", 8.0, 1, 1, sandbox)                 # mid used its share in hours
    strong = history.current_tier(names, 24, 25.0, sandbox, t=t0 + timedelta(hours=30))
    assert strong["tier"] == "strong" and strong["share_usd"] is None
    a = settings.assignments(1, env={}, tier="strong")
    assert a["coder"].model == "claude-opus-5-5"
    assert history.current_tier(names, 24, 25.0, sandbox, forced="mid")["tier"] == "mid"


def test_prices_follow_model_and_date():
    assert settings.price_for("google", "gemini-3.8-flash", day="2026-12-31") == (0.75, 3.75)
    assert settings.price_for("google", "gemini-3.8-flash", day="2027-01-01") == (1.50, 7.50)
    assert settings.price_for("anthropic", "claude-haiku-5-5", input_tokens=150_000) == (0.50, 2.50)
    assert settings.price_for("openai", "some-new-model") == settings.UNKNOWN_PRICE


def test_budget_never_goes_over_the_cap(sandbox, prices):
    # $0.04 short of the loop's share (this month's budget minus the $5 kept for the live AI Judges): the
    # planner's worst-case cost + reserve no longer fits
    share = history.month_cap() - config.IMPROVE.judge_reserve_usd
    history.add_spend("google", "planner", share - 0.04, 1, 1, sandbox)
    recs = loop.run_cycle(FakeLLM(), sandbox, years=1.0, prices=prices)
    assert recs and recs[0]["outcome"] == "skipped_budget"
    assert round(history.total_spend(sandbox), 6) == round(share - 0.04, 6)
    # at the share the loop does not even start a cycle: the rest is the Judges'
    history.add_spend("google", "planner", 0.04, 1, 1, sandbox)
    assert loop.run_cycle(FakeLLM(), sandbox, years=1.0, prices=prices) == []


def test_static_check_validates_strategy_settings():
    ok = FAKE_CHALLENGER.replace('    retrain_every = 21', '    retrain_every = 21\n    strategy = {"structure": "credit", "profit_take_pct": 0.5}')
    assert guards.static_check(ok) == []
    bad = FAKE_CHALLENGER.replace('    retrain_every = 21', '    retrain_every = 21\n    strategy = {"risk_per_trade_pct": 0.5}')
    assert any("risk_per_trade_pct" in p for p in guards.static_check(bad))


def test_challenger_strategy_is_used_by_the_backtest(prices, tmp_path):
    from agent.backtest import run_backtest
    code = FAKE_CHALLENGER.replace('    retrain_every = 21', '    retrain_every = 21\n    strategy = {"structure": "credit", '
                                   '"up_threshold": 0.52, "down_threshold": 0.48, "profit_take_pct": 0.5, "min_credit_to_width": 0.05}')
    cls = _cls(code, tmp_path)
    res = run_backtest(prices, model_factory=cls, bt=replace(config.BACKTEST, years=1.0), windows=3)
    assert res["strategy"]["structure"] == "credit" and res["full"]["trades"] > 0
    tr = res["_trades"]
    assert set(tr["structure"]) == {"credit"} and (tr["kind"] == "put").any()
    assert "profit target" in set(tr["reason"]) or "holding period over" in set(tr["reason"])


def test_event_features_are_calendar_facts_without_lookahead():
    import numpy as np
    from agent import events
    from agent.model import EVENT_FEATURES
    days = pd.bdate_range("2024-01-02", "2024-03-29")
    f = events.add_event_features(pd.DataFrame(index=days), "AAPL", 5,
                                  np.array(["2024-02-01", "2024-05-02"], dtype="datetime64[D]"))
    assert list(f.columns) == EVENT_FEATURES
    assert f.loc["2024-01-31", "ev_days_to_fomc"] == 0 and f.loc["2024-01-30", "ev_days_to_fomc"] == 1
    assert f.loc["2024-02-13", "ev_days_to_cpi"] == 0
    assert f.loc["2024-01-19", "ev_days_to_opex"] == 0          # third Friday of January
    assert f.loc["2024-01-02", "ev_days_to_earnings"] == events.CAP   # > 20 trading days ahead: not announced yet
    assert f.loc["2024-01-25", "ev_days_to_earnings"] == 5
    assert f.loc["2024-02-05", "ev_days_since_earnings"] == 2
    assert f.loc["2024-03-28", "ev_days_to_holiday"] == 1        # Good Friday 2024-03-29
    assert "2020-03-15" not in json.loads(events.DATES_FILE.read_text())["fomc"]   # unscheduled: not known ahead


def test_single_options_are_risk_capped(prices):
    from agent.backtest import run_backtest
    from agent.strategy import resolve
    p, _ = resolve({"structure": "single", "risk_per_trade_pct": 0.02})
    res = run_backtest(prices, strategy=p, bt=replace(config.BACKTEST, years=1.0), windows=3)
    tr = res["_trades"]
    assert len(tr) and set(tr["structure"]) == {"single"}
    assert (tr["entry_price"] * 100 * tr["qty"] <= 0.02 * 130_000).all()    # premium at risk <= 2% of equity
    assert (tr["pnl"] >= -tr["entry_price"] * 100 * tr["qty"] - 1e-6).all()  # can't lose more than the premium


def test_every_cycle_is_written_up_and_promising_versions_kept(sandbox, prices):
    from agent.improve import report

    weak = FAKE_CHALLENGER.replace("C=0.05", "C=0.001")
    ideas = json.dumps({"ideas": [{"title": "Idea one", "spec": "a", "rationale": "why one"},
                                  {"title": "Idea two", "spec": "b", "rationale": "why two"}]})
    code = "".join(f"```python\n{c}```\n" for c in (FAKE_CHALLENGER, weak))
    llm = FakeLLM({"planner": [ideas], "coder": [code, code], "adversary": ['{"verdict": "reject", "summary": "no"}']})
    recs = loop.run_cycle(llm, sandbox, years=1.0, prices=prices)
    reps = report.read_reports(sandbox)
    assert len(reps) == 1 and len(reps[0]["ideas"]) == len(recs)
    assert reps[0]["ideas"][0]["hypothesis"] == "why one" and reps[0]["ideas"][0]["why"]
    assert list((sandbox.scores / "cycle_reports").glob("*.md"))
    promising = json.loads((sandbox.scores / "promising.json").read_text())
    assert all(p["dev_return"] > 0 for p in promising)
    ctx = loop.planner_context(sandbox, "logreg")
    assert ctx["promising_but_rejected"] == report.for_planner(sandbox)
    assert "holdout" not in json.dumps(ctx["promising_but_rejected"])
    assert "locked" not in json.dumps(ctx["promising_but_rejected"])


def test_report_explains_outcomes_in_words():
    from agent.improve import report

    rec = {"id": "c1", "cycle": "x", "outcome": "failed_gate", "plan": {"title": "T", "rationale": "R"},
           "gate": {"checks": {"beats_by_margin": False, "wins_enough_windows": True}}}
    rep = report.cycle_report([rec])
    assert "not higher than the champion's by enough" in rep["ideas"][0]["why"]
    assert "Cycle x" in report.to_markdown(rep)
    assert report.describe_changes({"structure": "credit", "profit_take_pct": 0.5}).startswith("trades credit spreads")


def test_symbol_groups_backtest_and_planner_view(tmp_path):
    from agent import groups

    prices = synthetic_prices(sorted({s for g in groups.GROUPS.values() for s in g["symbols"]}), years=2.0)
    r = groups.run_one("index_funds", "logreg", prices, 0.5, None)
    assert r["symbols"] == ["SPY", "QQQ", "IWM", "DIA"] and "dev_return" in r and "return" in r
    out = tmp_path / "groups.json"
    out.write_text(json.dumps({"traded_now": ["SPY"], "groups": groups.GROUPS,
                               "results": [{**r, "is_champion": True}]}))
    view = groups.for_planner(out)
    assert view["index_funds"]["models"][0]["model"] == "logreg"
    assert '"return"' not in json.dumps(view) and "worst_dip" not in json.dumps(view)
    assert "index funds" in groups.verdict([{**r, "return": 0.1, "is_champion": True}]).lower()


def test_manual_structure_variant_is_a_valid_challenger():
    from agent.improve import manual

    code = (config.ROOT / "agent/models/challengers/c040_trailing_volatility_percen.py").read_text()
    for st in ("credit", "single"):
        v = manual.structure_variant(code, st)
        assert guards.static_check(v) == [] and f"'structure': '{st}'" in v
    with_strategy = FAKE_CHALLENGER.replace("class Challenger:", "class Challenger:\n    strategy = {'hold_days': 7}", 1)
    v = manual.structure_variant(with_strategy, "credit")
    assert "'hold_days': 7" in v and "'structure': 'credit'" in v and guards.static_check(v) == []
