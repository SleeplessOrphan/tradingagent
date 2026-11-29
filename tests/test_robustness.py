import csv
from datetime import date, timedelta

import numpy as np
import pandas as pd

from agent import drift, fills, health, log, montecarlo, run_daily, scoring
from agent.broker import Account, SpreadQuote
from agent.model import Forecast
from tests.test_run_daily import FakeBroker


# ---------------------------------------------------------------- 2. fragility numbers and gate checks

def test_new_metrics():
    eq = pd.Series([100, 110, 100, 95, 105, 111, 120], dtype=float,
                   index=pd.bdate_range("2024-01-01", periods=7))
    tr = pd.DataFrame({"pnl": [300.0, -100.0, 200.0, -100.0]})
    m = scoring.metrics(eq, pd.DataFrame(columns=["p_up", "y"]), tr)
    assert m["profit_factor"] == 2.5
    assert m["recovery_days"] == 3          # below 110 for 3 days (100, 95, 105) until 111
    assert m["calmar"] is not None and m["calmar"] > 0
    assert m["avg_trade_pnl"] == 75.0
    assert scoring.profit_factor(pd.Series([5.0, 1.0])) == 99.0
    assert scoring.profit_factor(pd.Series([-5.0])) == 0.0


def _res(score, pf, sharpe, rec):
    w = [{"score": score, "holdout": i == 5} for i in range(6)]
    return {"windows": w, "full": {"max_drawdown": -0.1, "trades": 50, "profit_factor": pf, "sharpe": sharpe,
                                   "recovery_days": rec}}


def test_gate_fragility_checks():
    champ = _res(0.10, 1.8, 1.2, 100)
    good = _res(0.12, 1.6, 1.0, 140)
    g = scoring.gate(good, champ, 0.002, 3, 0.01, 0.05, 0.03)
    assert g["passed"], g["checks"]
    assert not scoring.gate(_res(0.12, 0.9, 1.2, 100), champ, 0.002, 3, 0.01, 0.05, 0.03)["checks"]["profit_factor_ok"]
    assert not scoring.gate(_res(0.12, 1.8, 0.7, 100), champ, 0.002, 3, 0.01, 0.05, 0.03)["checks"]["sharpe_not_much_worse"]
    assert not scoring.gate(_res(0.12, 1.8, 1.2, 200), champ, 0.002, 3, 0.01, 0.05, 0.03)["checks"]["recovery_not_much_longer"]
    # a longer climb back is fine when the challenger makes more money than the champion
    richer, poorer = _res(0.12, 1.8, 1.2, 200), _res(0.12, 1.8, 1.2, 200)
    champ["full"]["total_return"], richer["full"]["total_return"], poorer["full"]["total_return"] = 0.9, 1.1, 0.8
    assert "recovery_not_much_longer" not in scoring.gate(richer, champ, 0.002, 3, 0.01, 0.05, 0.03)["checks"]
    assert not scoring.gate(poorer, champ, 0.002, 3, 0.01, 0.05, 0.03)["checks"]["recovery_not_much_longer"]
    # old results without the new numbers: the checks are skipped, not failed
    old = {"windows": good["windows"], "full": {"max_drawdown": -0.1, "trades": 5}}
    g = scoring.gate(old, champ, 0.002, 3, 0.01, 0.05, 0.03)
    assert g["passed"] and "profit_factor_ok" not in g["checks"]
    assert "sharpe_not_much_worse" not in scoring.gate(good, champ, 0.002, 3, 0.01, 0.05, 0.03, fragility={})["checks"]


# ---------------------------------------------------------------- 4. luck check

def test_montecarlo():
    r = np.array([0.02, -0.01, 0.03, -0.02, 0.01] * 10)
    m = montecarlo.simulate(r, runs=500)
    assert m["trades"] == 50
    assert m["shuffled"]["worst_dip_worst"] <= m["shuffled"]["worst_dip_median"] <= 0
    assert 0 <= m["resampled"]["chance_of_loss"] <= 1
    assert "typical result" in montecarlo.verdict(m)
    assert montecarlo.simulate(np.array([0.1]))["note"]


# ---------------------------------------------------------------- 1. real prices vs the price model

def test_implied_multiplier_recovers_the_model():
    vol20, mult = 0.30, 1.4
    from agent.backtest import _vertical
    mid = _vertical(100.0, 102.0, 102.0, "single", 35 / 365, 0.04, vol20 * mult, "call")
    row = {"quote_mid": mid, "vol20": vol20, "spot": 100, "long_strike": 102, "short_strike": 102, "dte": 35,
           "structure": "single", "kind": "call"}
    assert abs(fills.implied_multiplier(row) - mult) < 0.01


def test_fills_analysis_and_suggestions():
    rows = []
    for i in range(25):
        q = {"event": "quote", "spread_id": f"s{i}", "symbol": "AAPL", "structure": "single", "kind": "call",
             "long_strike": 102, "short_strike": 102, "dte": 35, "spot": 100, "vol20": 0.3, "quote_mid": 3.0,
             "model_price": 2.8, "run_at": "2026-12-01T15:00:00+00:00"}
        rows += [q, {"event": "open_fill", "spread_id": f"s{i}", "fill": 3.12, "run_at": "2026-12-01T16:00:00+00:00"}]
    a = fills.analyse(rows)
    assert a["entries_filled"] == 25 and abs(a["real_slippage"]["median"] - 0.04) < 1e-9
    assert a["suggested"]["slippage_pct"] == 0.04 and "iv_multiplier" in a["suggested"]
    assert "Suggested backtest settings" in a["verdict"]


def test_live_entry_logs_quote_and_fill(monkeypatch, tmp_path):
    fcs = [Forecast("A", pd.Timestamp.today(), 0.7)]
    monkeypatch.setattr(run_daily, "forecasts", lambda src: (fcs, {"A": 500.0}, run_daily.STRATEGY, "logreg"))
    b = FakeBroker()
    spreads = []
    run_daily.open_new(b, spreads, b.account(), "x", dry_run=False, today=date.today())
    assert len(spreads) == 1
    b.statuses[spreads[0].order_id] = "filled"
    b.held = {spreads[0].long_symbol, spreads[0].short_symbol}
    run_daily.reconcile(b, spreads, date.today())
    rows = list(csv.DictReader((log.DIR / "fills.csv").open()))
    assert [r["event"] for r in rows] == ["quote", "open_fill"]
    assert rows[0]["traded"] == "1" and rows[0]["model_price"] and rows[1]["fill"] == "1.1"


# ---------------------------------------------------------------- 5. kill switch

def test_kill_switch_pause_file_blocks_entries_only(monkeypatch):
    from agent import portfolio
    fcs = [Forecast("A", pd.Timestamp.today(), 0.7)]
    called = []
    monkeypatch.setattr(run_daily, "forecasts", lambda src: called.append(1) or (fcs, {"A": 500.0}, run_daily.STRATEGY, "x"))
    portfolio.PATH.parent.mkdir(parents=True, exist_ok=True)
    (portfolio.PATH.parent / "PAUSE").write_text("")
    b = FakeBroker()
    run_daily.open_new(b, [], b.account(), "x", False, date.today())
    assert not b.opened and not called
    hrows = list(csv.DictReader((log.DIR / "health.csv").open()))
    assert hrows[-1]["blocked"] == "1" and "paused" in hrows[-1]["reasons"]
    (portfolio.PATH.parent / "PAUSE").unlink()
    run_daily.open_new(b, [], b.account(), "x", False, date.today())
    assert len(b.opened) == 1


def test_kill_switch_failed_runs_and_mismatch(monkeypatch):
    fcs = [Forecast("A", pd.Timestamp.today(), 0.7)]
    monkeypatch.setattr(run_daily, "forecasts", lambda src: (fcs, {"A": 500.0}, run_daily.STRATEGY, "x"))
    b = FakeBroker()
    log.event("run failed: boom", "error")
    log.event("run failed: boom", "error")
    run_daily.open_new(b, [], b.account(), "x", False, date.today())
    assert not b.opened
    log.event("run finished (manage)")
    health.reset()
    health.note("picked up untracked X")
    run_daily.open_new(b, [], b.account(), "x", False, date.today())
    assert not b.opened
    health.reset()
    run_daily.open_new(b, [], b.account(), "x", False, date.today())
    assert len(b.opened) == 1


def test_kill_switch_stale_data_and_bad_forecasts():
    h = health.Health()
    health.check_data(h, pd.Timestamp(date.today() - timedelta(days=9)), date.today(), 0, 5)
    assert h.blocked
    h = health.Health()
    health.check_data(h, pd.Timestamp(date.today() - timedelta(days=4)), date.today(), 1, 5)
    assert not h.blocked
    h = health.Health()
    health.check_forecasts(h, [Forecast("A", pd.Timestamp.today(), float("nan"))])
    assert h.blocked
    h = health.Health()
    health.check_forecasts(h, [Forecast(s, pd.Timestamp.today(), 0.5) for s in "ABC"])   # "no view" is fine
    assert not h.blocked
    h = health.Health()   # one bad stock does not block the others (run_daily skips just that one)
    health.check_forecasts(h, [Forecast("A", pd.Timestamp.today(), float("nan")),
                               Forecast("B", pd.Timestamp.today(), 0.7)])
    assert not h.blocked and h.checks["forecasts_dropped"] == "A"


def test_bad_forecast_skips_only_that_stock(monkeypatch):
    health.reset()
    fcs = [Forecast("B", pd.Timestamp.today(), float("nan")), Forecast("A", pd.Timestamp.today(), 0.7)]
    monkeypatch.setattr(run_daily, "forecasts", lambda src: (fcs, {"A": 500.0, "B": 500.0}, run_daily.STRATEGY, "x"))
    b = FakeBroker()
    run_daily.open_new(b, [], b.account(), "x", False, date.today())
    assert len(b.opened) == 1


def test_fixed_mismatch_does_not_block(monkeypatch):
    fcs = [Forecast("A", pd.Timestamp.today(), 0.7)]
    monkeypatch.setattr(run_daily, "forecasts", lambda src: (fcs, {"A": 500.0}, run_daily.STRATEGY, "x"))
    health.reset()
    run_daily.adopt_untracked({"AAPL261218C00200000": (1, 2.0)}, [], date.today())   # picked up and managed
    b = FakeBroker()
    run_daily.open_new(b, [], b.account(), "x", False, date.today())
    assert len(b.opened) == 1
    health.reset()
    run_daily.adopt_untracked({"AAPL261218P00200000": (-1, 2.0)}, [], date.today())  # short leg: cannot fix
    b = FakeBroker()
    run_daily.open_new(b, [], b.account(), "x", False, date.today())
    assert not b.opened
    health.reset()


def test_adopted_position_is_noted():
    health.reset()
    run_daily.adopt_untracked({"AAPL261218C00200000": (1, 2.0)}, [], date.today())
    assert health.RUN_FIXED and not health.RUN_ISSUES   # picked up and managed: logged, does not block


def test_alert_lists_problems_since(tmp_path):
    log.event("KILL SWITCH: no new trades this run: paused", "error")
    probs = health.problems_since("2000-01-01", {"Account 1": log.DIR})
    assert probs and "KILL SWITCH" in probs[0]
    assert health.problems_since("2999-01-01", {"Account 1": log.DIR}) == []


# ---------------------------------------------------------------- 6. drift

def test_drift_flags_a_stock_gone_wrong():
    days = pd.bdate_range("2025-01-01", periods=80)
    rows = []
    for i, d in enumerate(days):
        rows.append({"date": d, "symbol": "AAPL", "p_up": 0.6, "y": 1.0 if i < 60 or i % 5 == 0 else 0.0})
        rows.append({"date": d, "symbol": "MSFT", "p_up": 0.6, "y": 1.0 if i % 2 else 0.0})
        rows.append({"date": d, "symbol": "QQQ", "p_up": 0.5, "y": 0.0})      # no view: ignored
    t = {r["symbol"]: r for r in drift.table(pd.DataFrame(rows))}
    assert t["AAPL"]["flag"] and not t["MSFT"]["flag"] and "QQQ" not in t


# ---------------------------------------------------------------- 3. stress

def test_missed_fills_is_repeatable():
    from agent.stress import MissFills
    fcs = [Forecast(s, pd.Timestamp("2025-01-02"), 0.7) for s in "ABCDEFGHIJKLMNOPQRST"]
    a = [MissFills(0.25).adjust(0, pd.Timestamp("2025-01-02"), f) is None for f in fcs]
    b = [MissFills(0.25).adjust(0, pd.Timestamp("2025-01-02"), f) is None for f in fcs]
    assert a == b and 0 < sum(a) < len(a)


def test_stress_crash_table():
    from agent.stress import crash_table
    idx = pd.bdate_range("2020-01-01", "2020-06-30")
    curve = pd.Series(np.linspace(100, 90, len(idx)), index=idx)
    spy = pd.DataFrame({"close": np.linspace(300, 250, len(idx))}, index=idx)
    t = crash_table(curve, spy)
    assert t["covid_2020"]["ours"]["return"] < 0 and t["covid_2020"]["spy"]["return"] < 0
    assert t["bear_2022"]["ours"] is None


# ---------------------------------------------------------------- daily loss guard (stay inside the 5% rule)

def test_guard_does_not_cap_normal_days():
    """No blanket cap: sizing on a normal day is exactly what it was before the guard (Kirsten, 2026-11-29)."""
    from agent import config
    from agent.risk import check_trade
    assert not hasattr(config.GUARD, "max_open_risk_pct")
    # 20% already at risk: under the contest's 25%, so a 2.3% trade still goes ahead at full size
    g = check_trade(100_000, 100_000, open_positions=1, max_loss_per_share=2.0, open_risk=20_000, risk_pct=0.023)
    assert g.allowed and g.qty == 11


def test_guard_daily_stop_is_four_percent():
    from agent.risk import daily_loss_hit
    assert daily_loss_hit(96_000, 100_000, params=run_daily.STRATEGY.__class__(daily_loss_stop_pct=0.05))
    assert not daily_loss_hit(96_500, 100_000, params=run_daily.STRATEGY.__class__(daily_loss_stop_pct=0.05))


def test_guard_flattens_biggest_losers_first_and_blocks_the_day(monkeypatch):
    from agent import guard, portfolio
    today = date.today()
    exp = (today + timedelta(days=20)).isoformat()
    a = portfolio.Spread("A", "call", "AL", "", 100, 100, exp, 1, 1.0, today.isoformat(), status="open", structure="single")
    bsp = portfolio.Spread("B", "call", "BL", "", 100, 100, exp, 1, 1.0, today.isoformat(), status="open", structure="single")
    order = []
    b = FakeBroker()
    b.close_spread = lambda l, s, q, cid: order.append(l) or f"c{len(order)}"
    sent = guard.losers_first([a, bsp], {"AL": -100.0, "BL": -900.0})
    assert [s.symbol for s in sent] == ["B", "A"]
    guard.flatten(b, [a, bsp], today, False, "test")
    assert {a.status, bsp.status} == {"closing"} and a.close_reason == "daily loss guard"
    assert guard.triggered(Account(95_900, 0, 100_000, 0)) and not guard.triggered(Account(96_100, 0, 100_000, 0))
    guard.mark_stopped(today)
    assert guard.stopped_today("account1", today)
    h = health.before_forecasts(Account(99_000, 0, 100_000, 0), [], today)
    assert h.blocked and not h.checks["daily_loss_guard"]


def test_guard_closes_from_the_15_minute_check_are_adopted():
    import json
    from agent import config, guard, portfolio
    today = date.today()
    s = portfolio.Spread("A", "call", "AL", "", 100, 100, (today + timedelta(days=20)).isoformat(), 1, 1.0,
                         today.isoformat(), status="open", structure="single")
    p = guard.guard_file("account1")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"date": today.isoformat(), "fired": True, "closes": [{"spread_id": s.id, "order_id": "g1"}]}))
    assert guard.apply_closes([s], "account1", today) == 1
    assert s.status == "closing" and s.close_order_id == "g1"
    assert guard.stopped_today("account1", today)


def test_backtest_guard_keeps_crash_days_inside_the_limit(prices):
    from dataclasses import replace
    from agent import config
    from agent.backtest import run_backtest
    from agent.config import BACKTEST
    bt = replace(BACKTEST, years=1.0)
    trade = {k: prices[k] for k in ("SPY", "QQQ")}
    res = run_backtest(trade, bt=bt, train_prices={"AAPL": prices["AAPL"]}, windows=2)
    curve = res["_curve"]
    assert curve.pct_change().min() > -config.RISK.daily_loss_stop_pct - 0.02


def test_research_lines_can_turn_the_guard_off(monkeypatch):
    from agent import config
    monkeypatch.setattr(config, "GUARD", config.GUARD)
    config.research_without_guard()
    assert config.GUARD.stop_pct == 1.0
