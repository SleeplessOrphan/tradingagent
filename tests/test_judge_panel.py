"""AI Judge design (agreed 28 Nov 2026): account 2 copies account 1's plan, a panel only resizes, a hash-chained
ledger records it all, and the nightly scoring / clone check / weekly review work from that ledger."""
import json
from datetime import date, timedelta

import pandas as pd
import pytest

from agent import judge, ledger, plan, portfolio, run_daily
from agent.broker import SpreadQuote
from agent.improve.llm import Reply
from agent.model import Forecast
from agent.strategy import TradeIdea
from tests.test_run_daily import FakeBroker

UP = '{"decision":"up","confidence":0.7,"size":%s,"reason":"r","evidence":%s,"reasoning":"because"}'


@pytest.fixture
def acct2(isolated_files, monkeypatch, tmp_path):
    from agent import log as logmod
    from agent.improve import history

    real = history.Paths
    monkeypatch.setattr(history, "Paths", lambda: real(scores=tmp_path / "scores"))   # isolated budget
    monkeypatch.setattr(plan, "code_version", lambda: "test-sha")
    from agent import config
    monkeypatch.setattr(config, "SCORE_DIR", tmp_path / "scores")       # judge_report.json stays in the sandbox
    for k in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(k, "x")
    monkeypatch.delenv("JUDGE_ADVISORS", raising=False)
    monkeypatch.delenv("JUDGE_CHAIR", raising=False)
    return logmod


def _account1_plan(monkeypatch, symbols=("A", "B", "C")):
    fcs = [Forecast(s, pd.Timestamp.today(), 0.7) for s in symbols]
    monkeypatch.setattr(run_daily, "forecasts",
                        lambda src: (fcs, {f.symbol: 500.0 for f in fcs}, run_daily.STRATEGY, "logreg"))
    monkeypatch.setattr(run_daily, "JUDGE", False)
    b1 = FakeBroker()
    spreads1 = []
    run_daily.open_new(b1, spreads1, b1.account(), "x", dry_run=False, today=date.today())
    return b1, spreads1


def _to_account2(logmod, monkeypatch, isolated_files):
    monkeypatch.setattr(run_daily, "JUDGE", True)
    monkeypatch.setattr(logmod, "DIR", isolated_files / "logs" / "account2")
    monkeypatch.setattr(portfolio, "PATH", isolated_files / "state" / "account2" / "positions.json")


class PanelLLM:
    """Replies by vendor; records who was asked."""

    def __init__(self, google="", openai="", anthropic='{"size":1.0,"accepted":"both","reason":"chair"}'):
        self.text = {"google": google, "openai": openai, "anthropic": anthropic}
        self.calls = []

    def ask(self, a, system, prompt):
        self.calls.append((a.vendor, a.model, a.role))
        t = self.text[a.vendor]
        if isinstance(t, Exception):
            raise t
        return Reply(t, a.vendor, a.model, 2000, 500)


def _trade():
    fc = Forecast("SPY", pd.Timestamp.today(), 0.7)
    idea = TradeIdea("SPY", "call", 0.7, 0.2, 500, 525, structure="debit", bullish=True)
    q = SpreadQuote("SPYC500", "SPYC525", 500, 525, date.today() + timedelta(days=21), mid=1.0, natural=1.2)
    return fc, idea, q


def test_account2_copies_account1_plan_and_only_the_size_changes(acct2, monkeypatch, isolated_files):
    b1, spreads1 = _account1_plan(monkeypatch)
    p = plan.load(date.today())
    assert p and p["fingerprint"] == plan.fingerprint(p) and len(p["entries"]) == 3
    assert all(e["placed"] and e["account1_spread_id"] for e in p["entries"])
    _to_account2(acct2, monkeypatch, isolated_files)
    sizes = {"A": 0.0, "B": 1.5, "C": 1.0}
    monkeypatch.setattr(judge, "review", lambda fc, *a, **k: (sizes[fc.symbol], "why", {"advisors": []}))
    b2 = FakeBroker()
    b2.find_spread = lambda *a, **k: pytest.fail("account 2 must not look up its own option")
    spreads2 = []
    run_daily.open_from_plan(b2, spreads2, b2.account(), dry_run=False, today=date.today())
    q1 = {q.long_symbol: (n, lim) for q, n, lim in b1.opened}
    q2 = {q.long_symbol: (n, lim) for q, n, lim in b2.opened}
    assert set(q2) == {"BC500", "CC500"}                               # A skipped, nothing new
    for sym, (n, lim) in q2.items():
        assert lim == q1[sym][1]                                       # same contract, same limit price
    assert q2["CC500"][0] == q1["CC500"][0]                            # size 1.0 = same count
    assert q2["BC500"][0] == plan.sized_qty(q1["BC500"][0], 1.5)       # size 1.5, within the contest limits
    assert q2["BC500"][0] * 100 * 1.06 <= 100_000 * 0.05
    rows = ledger.read()
    assert [r["kind"] for r in rows] == ["decision"] * 3 and ledger.verify()["ok"]
    assert {r["plan_entry"]["symbol"]: r["qty_used"] for r in rows} == {"A": 0, "B": q2["BC500"][0], "C": q2["CC500"][0]}
    assert spreads2[0].hold_days == spreads1[1].hold_days


def test_account2_refuses_a_missing_changed_or_foreign_plan(acct2, monkeypatch, isolated_files):
    import csv
    _to_account2(acct2, monkeypatch, isolated_files)
    monkeypatch.setattr(judge, "review", lambda *a, **k: pytest.fail("no AI call without a plan"))
    b = FakeBroker()
    run_daily.open_from_plan(b, [], b.account(), False, date.today())          # no plan at all
    plan.write(date.today(), [{"symbol": "A", "placed": True}], True, False)
    f = plan.plan_dir() / f"{date.today().isoformat()}.json"
    body = json.loads(f.read_text()); body["entries"][0]["symbol"] = "Z"; f.write_text(json.dumps(body))
    run_daily.open_from_plan(b, [], b.account(), False, date.today())          # altered
    monkeypatch.setattr(plan, "code_version", lambda: "other-sha")
    plan.write(date.today(), [], True, False)
    monkeypatch.setattr(plan, "code_version", lambda: "test-sha")
    run_daily.open_from_plan(b, [], b.account(), False, date.today())          # made by other code
    assert b.opened == []
    reasons = [r["reason"] for r in csv.DictReader((isolated_files / "logs" / "account2" / "skips.csv").open())]
    assert "no trade plan" in reasons[0] and "fingerprint" in reasons[1] and "different code" in reasons[2]


def test_panel_rules_are_enforced_in_code(acct2, monkeypatch, isolated_files, tmp_path):
    monkeypatch.setattr(acct2, "DIR", tmp_path / "logs" / "account2")
    fc, idea, q = _trade()
    ev = '["CPI came in soft"]'
    # chair asks 1.5 but may not exceed the larger advisor size
    llm = PanelLLM(UP % (1.2, ev), UP % (0.8, ev), '{"size":1.5,"accepted":"A","reason":"strong"}')
    size, why, rec = judge.review(fc, idea, q, 500.0, llm=llm)
    assert size == 1.2 and "capped" in why
    assert [c[:2] for c in llm.calls].count(("anthropic", "claude-sonnet-5-5")) == 1
    assert {c[1] for c in llm.calls} == {"gemini-4-argon", "gpt-6.2-sol", "claude-sonnet-5-5"}
    assert rec["briefing"] and {a["label"] for a in rec["advisors"]} == {"A", "B"}
    # both say skip / disagree with the direction -> 0, and the chair is not paid
    llm = PanelLLM('{"decision":"skip","confidence":0.6,"size":0,"reason":"earnings"}',
                   '{"decision":"down","confidence":0.6,"size":1,"reason":"weak"}')
    assert judge.review(fc, idea, q, 500.0, llm=llm)[0] == 0.0 and all(c[0] != "anthropic" for c in llm.calls)
    # size above 1 with no evidence is cut to 1
    llm = PanelLLM(UP % (1.5, "[]"), RuntimeError("down"), '{"size":1.5,"reason":"x"}')
    assert judge.review(fc, idea, q, 500.0, llm=llm)[0] == 1.0
    # chair fails -> the smaller advisor size
    llm = PanelLLM(UP % (1.4, ev), UP % (0.6, ev), "garbage")
    assert judge.review(fc, idea, q, 500.0, llm=llm)[0] == 0.6
    # every model fails -> normal size, not "no trade"
    llm = PanelLLM(RuntimeError("x"), "not json", RuntimeError("y"))
    size, why, rec = judge.review(fc, idea, q, 500.0, llm=llm)
    assert size == 1.0 and "normal size" in why


def test_budget_used_up_means_normal_size(acct2, monkeypatch, tmp_path):
    from agent.improve import history
    monkeypatch.setattr(acct2, "DIR", tmp_path / "logs" / "account2")
    (tmp_path / "scores").mkdir(exist_ok=True)
    (tmp_path / "scores" / "ai_spend.json").write_text(
        json.dumps({history.month_key(): {"total_usd": history.month_cap()}}))   # this month's budget used
    fc, idea, q = _trade()
    llm = PanelLLM(UP % (0.0, "[]"), UP % (0.0, "[]"))
    size, why, _ = judge.review(fc, idea, q, 500.0, llm=llm)
    assert size == 1.0 and llm.calls == [] and "budget" in why
    assert history.judge_spend(history.Paths()) == 0


def test_panel_costs_count_in_the_budget(acct2, monkeypatch, tmp_path):
    from agent.improve import history
    monkeypatch.setattr(acct2, "DIR", tmp_path / "logs" / "account2")
    fc, idea, q = _trade()
    judge.review(fc, idea, q, 500.0, llm=PanelLLM(UP % (1.2, '["x"]'), UP % (1.0, '["y"]')))
    spent = history.judge_spend(history.Paths())
    assert 0 < spent < 0.2 and history.total_spend(history.Paths()) == spent


def test_ledger_detects_any_edit(tmp_path):
    f = tmp_path / "ledger.jsonl"
    for i in range(3):
        ledger.append("decision", {"n": i, "size": 1.0}, f)
    assert ledger.verify(f)["ok"] and ledger.verify(f)["lines"] == 3
    lines = f.read_text().splitlines()
    f.write_text("\n".join([lines[0], lines[1].replace('"size": 1.0', '"size": 1.5'), lines[2]]) + "\n")
    v = ledger.verify(f)
    assert not v["ok"] and "line 2" in v["problem"]
    f.write_text("\n".join([lines[0], lines[2]]) + "\n")                        # a line removed
    assert not ledger.verify(f)["ok"]


def test_scores_value_added_and_clone_check(acct2, monkeypatch, isolated_files):
    from agent import judge_score

    b1, spreads1 = _account1_plan(monkeypatch, symbols=("A", "B"))
    _to_account2(acct2, monkeypatch, isolated_files)
    adv = lambda s: {"vendor": "google", "model": "g", "size": s, "label": "A",   # noqa: E731
                     "verdict": {"decision": "up", "confidence": 0.8, "size": s, "reason": ""}}
    sizes = {"A": (0.0, adv(0.0)), "B": (1.5, adv(1.0))}
    monkeypatch.setattr(judge, "review", lambda fc, *a, **k: (sizes[fc.symbol][0], "why",
                                                              {"advisors": [sizes[fc.symbol][1]]}))
    b2 = FakeBroker()
    spreads2 = []
    run_daily.open_from_plan(b2, spreads2, b2.account(), False, date.today())
    portfolio.save(spreads2)
    # account 1's trades close: A lost $0.50 a share, B made $1.00 a share
    logs = isolated_files / "logs"
    for s, px in ((spreads1[0], 0.56), (spreads1[1], 2.06)):
        run_daily.log.append("trades", {"action": "closed", "spread_id": s.id, "price": px}, logs)
        s.status, s.closed_on = "closed", date.today().isoformat()
    portfolio.save(spreads1, isolated_files / "state" / "positions.json")
    rep = judge_score.report()
    qa, qb = spreads1[0].qty, spreads1[1].qty
    panel = rep["scores"]["panel"]
    assert panel["trades"] == 2 and panel["skipped"] == 1 and panel["skips_that_dodged_a_loss"] == 1
    # skipping A saved its loss; 1.5x on B added half of B's profit (rounded to whole contracts)
    expect = round(qa * -50.0 * -1, 2) + round((plan.sized_qty(qb, 1.5) / qb - 1) * qb * 100.0, 2)
    assert panel["value_added_usd"] == pytest.approx(expect, abs=0.05)
    assert rep["scores"]["google:g"]["skipped"] == 1                     # each advisor is scored on its own
    assert rep["ledger"]["ok"] and rep["new_outcomes"] == 2
    assert judge_score.report()["new_outcomes"] == 0                     # outcomes are only added once
    # account 2 closed B on the same day as account 1: a clean clone ...
    spreads2[0].status, spreads2[0].closed_on = "closed", date.today().isoformat()
    portfolio.save(spreads2)
    assert judge_score.clone_check(date.today() + timedelta(days=1)) == []
    # ... but a trade account 1 never planned is caught
    with (logs / "account2" / "trades.csv").open("a") as fh:
        fh.write(f"{date.today().isoformat()}T15:00:00+00:00,open,Z,call,ZC1,,,1,1.0,o9,submitted,,single,zz,\n")
    issues = judge_score.clone_check(date.today() + timedelta(days=1))
    assert any("not on account 1's plan" in i for i in issues)
    rec = judge_score.recent_record()
    assert rec["finished_trades"] == 2 and len(rec["last_decisions"]) == 2


def test_weekly_review_needs_three_cited_trades(acct2):
    from agent import judge_review
    good = '{"lessons":[{"lesson":"earnings alone is no reason to skip","evidence":[1,2,3]},' \
           '{"lesson":"one fluke","evidence":[1]},{"lesson":"made-up ids","evidence":[7,8,9]}]}'
    out = judge_review.parse(good, {1, 2, 3, 4})
    assert out == [{"lesson": "earnings alone is no reason to skip", "evidence": [1, 2, 3]}]
    assert judge_review.run(date.today())["ran"] is False                 # nothing finished yet: no AI call


def test_loop_keeps_five_dollars_for_the_judges(tmp_path):
    from agent.improve import loop
    from agent.improve.history import Paths
    from agent.improve.history import month_cap, month_key
    p = Paths(scores=tmp_path / "scores")
    cap = month_cap()                                                     # this month's budget ($25 from Dec 2026)
    assert loop.loop_caps(p) == (cap - 5, cap - 5)
    (tmp_path / "logs" / "account2").mkdir(parents=True)
    (tmp_path / "logs" / "account2" / "judgements.csv").write_text(f"run_at,cost_usd\n{month_key()}-01T15:00:00,2.0\n")
    assert loop.loop_caps(p) == (cap - 3, cap - 3)                        # the Judges spent $2 of their $5
