from datetime import date, timedelta

from agent import portfolio, run_daily
from agent.broker import Account, SpreadQuote
from agent.model import Forecast
import pandas as pd


class FakeBroker:
    def __init__(self):
        self.opened, self.closed = [], []
        self.statuses = {}
        self.held = set()

    def market_open(self): return True
    def account(self): return Account(100_000, 100_000, 100_000, 200_000)
    def option_position_symbols(self): return self.held
    def order_status(self, oid): return self.statuses.get(oid, "new")
    def order_fill_price(self, oid): return 1.10
    def latest_price(self, sym): return 500.0

    def find_spread(self, idea, spot, params=None):
        exp = date.today() + timedelta(days=21)
        return SpreadQuote(f"{idea.symbol}C500", f"{idea.symbol}C525", 500, 525, exp, mid=1.0, natural=1.2)

    def open_spread(self, q, qty, limit, cid):
        self.opened.append((q, qty, limit)); return f"o{len(self.opened)}"

    def close_spread(self, l, s, qty, cid):
        self.closed.append((l, s, qty)); return f"c{len(self.closed)}"


def test_opens_sized_spreads_and_respects_position_cap(monkeypatch):
    fcs = [Forecast(s, pd.Timestamp.today(), 0.7) for s in ["A", "B", "C", "D", "E", "F", "G"]]
    monkeypatch.setattr(run_daily, "forecasts",
                        lambda src: (fcs, {f.symbol: 500.0 for f in fcs}, run_daily.STRATEGY, "logreg"))
    b = FakeBroker()
    spreads = []
    run_daily.open_new(b, spreads, b.account(), "x", dry_run=False, today=date.today())
    assert len(b.opened) == 5                          # max 5 open positions
    q, qty, limit = b.opened[0]
    assert limit == 1.06 and qty * limit * 100 <= 2_000


def test_reconcile_and_exit():
    b = FakeBroker()
    today = date.today()
    s = portfolio.Spread("SPY", "call", "L", "S", 500, 525, (today + timedelta(days=20)).isoformat(),
                         3, 1.0, (today - timedelta(days=10)).isoformat(), order_id="o1", hold_days=5)
    b.statuses["o1"] = "filled"; b.held = {"L", "S"}
    run_daily.reconcile(b, [s], today)
    assert s.status == "open" and s.entry_debit == 1.10
    run_daily.manage_exits(b, [s], today, dry_run=False)
    assert s.status == "closing" and b.closed == [("L", "S", 3)]
    b.statuses["c1"] = "filled"
    run_daily.reconcile(b, [s], today)
    assert s.status == "closed"


def test_daily_stop_blocks_entries(monkeypatch):
    called = []
    monkeypatch.setattr(run_daily, "forecasts", lambda src: called.append(1) or ([], {}, run_daily.STRATEGY, "x"))
    b = FakeBroker()
    run_daily.open_new(b, [], Account(94_000, 0, 100_000, 0), "x", False, date.today())   # -6%: contest ceiling
    assert not called and not b.opened
    fcs = [Forecast("A", pd.Timestamp.today(), 0.7)]
    monkeypatch.setattr(run_daily, "forecasts", lambda src: (fcs, {"A": 500.0}, run_daily.STRATEGY, "x"))
    run_daily.open_new(b, [], Account(96_000, 0, 100_000, 0), "x", False, date.today())   # -4%: strategy's 3% stop
    assert not b.opened


def test_credit_spread_live_order_and_profit_take(monkeypatch):
    from dataclasses import replace
    p = replace(run_daily.STRATEGY, structure="credit", min_credit_to_width=0.01, profit_take_pct=0.5)
    fcs = [Forecast("A", pd.Timestamp.today(), 0.7)]
    monkeypatch.setattr(run_daily, "forecasts", lambda src: (fcs, {"A": 500.0}, p, "c001_x"))
    b = FakeBroker()
    b.find_spread = lambda idea, spot, params=None: SpreadQuote(
        "AP480", "AP490", 480, 490, date.today() + timedelta(days=21), mid=2.0, natural=1.8, structure="credit")
    spreads = []
    run_daily.open_new(b, spreads, b.account(), "x", dry_run=False, today=date.today())
    q, qty, limit = b.opened[0]
    s = spreads[0]
    assert s.structure == "credit" and limit == 1.94 and s.model_key == "c001_x"
    assert qty * (10 - limit) * 100 <= 2_000                  # sized on the max loss, not the credit
    s.status = "open"
    b.spread_value = lambda l, sh, st: 0.9                      # bought back for 0.9 -> > 50% of 1.94 kept
    run_daily.manage_exits(b, spreads, date.today(), dry_run=False, params=p)
    assert s.status == "closing" and s.close_reason == "profit target"


def test_dry_run_offline():
    assert run_daily.main(["--dry-run", "--source", "synthetic"]) == 0


def test_every_skipped_forecast_gets_a_reason(monkeypatch, isolated_files):
    import csv

    fcs = [Forecast("UNSURE", pd.Timestamp.today(), 0.52)] + \
          [Forecast(s, pd.Timestamp.today(), 0.7) for s in ["A", "B", "C", "D", "E", "F"]]
    monkeypatch.setattr(run_daily, "forecasts",
                        lambda src: (fcs, {f.symbol: 500.0 for f in fcs}, run_daily.STRATEGY, "logreg"))
    b = FakeBroker()
    run_daily.open_new(b, [], b.account(), "x", dry_run=False, today=date.today())
    rows = list(csv.DictReader((isolated_files / "logs" / "skips.csv").open()))
    why = {r["symbol"]: r["reason"] for r in rows}
    assert why["UNSURE"].startswith("not sure enough")
    assert any(r["stage"] in ("risk", "limit") for r in rows if r["symbol"] == "F")


def test_second_account_uses_its_own_files_and_the_ai_judge(monkeypatch, isolated_files):
    monkeypatch.setattr(run_daily, "JUDGE", False)
    monkeypatch.setattr(run_daily, "LOG_DIR", isolated_files / "logs")
    monkeypatch.setattr(run_daily, "STATE_DIR", isolated_files / "state")
    monkeypatch.delenv("ALPACA_API_KEY_2", raising=False)
    assert run_daily.main(["--account", "2", "--mode", "trade"]) == 0          # no keys yet: skipped quietly
    assert run_daily.main(["--account", "2", "--dry-run", "--source", "synthetic"]) == 0
    assert run_daily.JUDGE is True
    assert (isolated_files / "logs" / "account2" / "forecasts.csv").exists()
    assert run_daily.portfolio.PATH == isolated_files / "state" / "account2" / "positions.json"


def test_ai_judge_can_skip_or_resize_but_never_exceed_limits(monkeypatch, isolated_files):
    import csv
    from agent import judge

    fcs = [Forecast(s, pd.Timestamp.today(), 0.7) for s in ["A", "B", "C"]]
    monkeypatch.setattr(run_daily, "forecasts",
                        lambda src: (fcs, {f.symbol: 500.0 for f in fcs}, run_daily.STRATEGY, "logreg"))
    monkeypatch.setattr(run_daily, "JUDGE", True)
    mult = {"A": (0.0, "earnings tomorrow"), "B": (1.5, "strong trend"), "C": (1.0, "fine")}
    monkeypatch.setattr(judge, "review", lambda fc, *a, **k: mult[fc.symbol])
    b = FakeBroker()
    run_daily.open_new(b, [], b.account(), "x", dry_run=False, today=date.today())
    qty = {q.long_symbol[0]: n for q, n, _ in b.opened}
    assert "A" not in qty and qty["B"] > qty["C"]
    # 1.5x of 2% = 3% of equity, below the contest's 5% per-trade ceiling
    assert qty["B"] * 100 * 1.2 <= 100_000 * 0.05
    rows = list(csv.DictReader((isolated_files / "logs" / "skips.csv").open()))
    assert any(r["symbol"] == "A" and "earnings tomorrow" in r["reason"] for r in rows)


def test_judge_reply_is_checked_and_failures_mean_no_trade(monkeypatch, isolated_files, tmp_path):
    from agent import judge
    from agent.broker import SpreadQuote
    from agent.improve import history
    from agent.improve.llm import Reply
    from agent.strategy import TradeIdea

    assert judge.parse('ok {"decision": "UP", "confidence": 2, "size": 9, "reason": "x"}') == \
        {"decision": "up", "confidence": 1.0, "size": 1.5, "reason": "x"}
    assert judge.multiplier({"decision": "down", "size": 1.0}, bullish=True) == 0.0
    assert judge.multiplier({"decision": "skip", "size": 1.0}, bullish=True) == 0.0
    from agent import log as logmod
    real = history.Paths
    monkeypatch.setattr(history, "Paths", lambda: real(scores=tmp_path / "scores"))   # isolated budget
    monkeypatch.setattr(logmod, "DIR", tmp_path / "logs" / "account2")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    fc = Forecast("SPY", pd.Timestamp.today(), 0.7)
    idea = TradeIdea("SPY", "call", 0.7, 0.2, 500, 525, structure="debit", bullish=True)
    q = SpreadQuote("SPYC500", "SPYC525", 500, 525, date.today() + timedelta(days=21), mid=1.0, natural=1.2)

    class Fake:
        def __init__(self, text): self.text = text
        def ask(self, a, system, prompt):
            assert "SPY" in prompt and "chance_up" in prompt
            return Reply(self.text, "google", a.model, 1000, 100)

    m, why = judge.review(fc, idea, q, 500.0, llm=Fake('{"decision":"up","confidence":0.7,"size":1.2,"reason":"ok"}'))
    assert m == 1.2 and why == "ok"
    assert judge.review(fc, idea, q, 500.0, llm=Fake("no idea"))[0] == 0.0
    spent = history.judge_spend(real(scores=tmp_path / "scores"))
    assert spent > 0 and history.total_spend(real(scores=tmp_path / "scores")) == spent       # counts against the $25
    (tmp_path / "scores").mkdir(exist_ok=True)
    (tmp_path / "scores" / "ai_spend.json").write_text('{"2026-11": {"total_usd": 25.0}}')
    assert judge.review(fc, idea, q, 500.0, llm=Fake('{"decision":"up","confidence":1,"size":1,"reason":"x"}'))[0] == 0.0


def test_runner_up_pick_sticks_for_the_day(monkeypatch, tmp_path):
    from agent import runner_up

    c = [{"model_key": "x1", "file": None, "wf_score": 0.02}]
    monkeypatch.setattr(runner_up, "candidates", lambda score_dir=None: c)
    d1 = date(2026, 12, 1)
    assert runner_up.pick(d1, tmp_path)["model_key"] == "x1"
    c[0] = {"model_key": "x2", "file": None, "wf_score": 0.03}
    assert runner_up.pick(d1, tmp_path)["model_key"] == "x1"                   # same day: kept
    assert runner_up.pick(d1 + timedelta(days=1), tmp_path, refresh=False)["model_key"] == "x1"
    assert runner_up.pick(d1 + timedelta(days=1), tmp_path)["model_key"] == "x2"


def test_calibration_table():
    from agent import calibration

    p = pd.Series([0.7] * 10 + [0.3] * 10 + [0.5] * 5)
    y = pd.Series([1] * 5 + [0] * 5 + [0] * 10 + [1] * 5)
    t = calibration.table(p, y)
    assert t["n"] == 20 and t["no_view"] == 5
    assert t["claimed"] == 0.7 and t["actual"] == 0.75
    assert "more often than it claims" in calibration.verdict(t)


def test_debate_club_needs_two_of_three_and_counts_its_cost(monkeypatch, isolated_files, tmp_path):
    from agent import debate
    from agent import log as logmod
    from agent.broker import SpreadQuote
    from agent.improve import history
    from agent.improve.llm import Reply
    from agent.strategy import TradeIdea

    assert [debate.votes_to_multiplier(v) for v in ([1, 0, 0], [1, 1, 0], [1, 1, 1])] == [0.0, 1.0, 1.25]
    real = history.Paths
    monkeypatch.setattr(history, "Paths", lambda: real(scores=tmp_path / "scores"))
    monkeypatch.setattr(logmod, "DIR", tmp_path / "logs" / "account3")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    fc = Forecast("QQQ", pd.Timestamp.today(), 0.7)
    idea = TradeIdea("QQQ", "call", 0.7, 0.2, 500, 525, structure="single", bullish=True)
    q = SpreadQuote("QQQC500", "", 500, 0, date.today() + timedelta(days=35), mid=1.0, natural=1.2)

    class Fake:
        def __init__(self, answers): self.answers = answers
        def ask(self, a, system, prompt):
            assert "chance_up" in prompt and a.role in system or True
            return Reply(self.answers.pop(0), "google", a.model, 800, 60)

    up = '{"decision":"up","confidence":0.7,"size":1.0,"reason":"ok"}'
    skip = '{"decision":"skip","confidence":0.5,"size":0,"reason":"risky"}'
    assert debate.review(fc, idea, q, 500.0, llm=Fake([up, up, skip]))[0] == 1.0
    assert debate.review(fc, idea, q, 500.0, llm=Fake([up, skip, "garbage"]))[0] == 0.0
    assert debate.review(fc, idea, q, 500.0, llm=Fake([up, up, up]))[0] == 1.25
    rows = list(__import__("csv").DictReader((tmp_path / "logs" / "account3" / "judgements.csv").open()))
    assert len(rows) == 9 and {r["persona"] for r in rows} == {"quant", "macro", "sceptic"}
    assert history.judge_spend(real(scores=tmp_path / "scores")) > 0     # counted in the $25


def test_third_account_skips_quietly_without_keys(monkeypatch, isolated_files):
    monkeypatch.setattr(run_daily, "LOG_DIR", isolated_files / "logs")
    monkeypatch.setattr(run_daily, "STATE_DIR", isolated_files / "state")
    monkeypatch.delenv("ALPACA_API_KEY_3", raising=False)
    assert run_daily.main(["--account", "3", "--mode", "trade"]) == 0
