"""Code-review fixes (2026-11-28): live order safety, partial fills, risk counting and data timing."""
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from agent import portfolio, run_daily
from agent.broker import SpreadQuote, quote_ok
from agent.data import completed_bars
from agent.model import Forecast

from .test_run_daily import FakeBroker


class SingleBroker(FakeBroker):
    """Single options, real-looking OCC symbols, positions with quantities, and an optional failure."""

    def __init__(self, fail_on=None):
        super().__init__()
        self.fail_on, self.positions, self.filled, self.ids = fail_on, {}, {}, []

    def find_spread(self, idea, spot, params=None):
        if idea.symbol == self.fail_on:
            raise RuntimeError("Alpaca hiccup")
        exp = date.today() + timedelta(days=35)
        sym = f"{idea.symbol}{exp:%y%m%d}C00500000"
        return SpreadQuote(sym, "", 500, 500, exp, mid=5.0, natural=5.2, structure="single")

    def option_positions(self): return self.positions
    def order_filled_qty(self, oid): return self.filled.get(oid, 0)

    def close_spread(self, l, s, qty, cid):
        self.ids.append(cid)
        return super().close_spread(l, s, qty, cid)


def _single_params():
    from agent.strategy import resolve
    p, problems = resolve({"structure": "single", "direction": "long_only", "max_premium_pct": 0.05})
    assert not problems
    return p


def test_positions_are_saved_after_each_order_and_one_failure_skips_one_symbol(monkeypatch, isolated_files):
    fcs = [Forecast(s, pd.Timestamp.today(), 0.8 - i * 0.01) for i, s in enumerate(["A", "B", "C"])]
    params = _single_params()
    monkeypatch.setattr(run_daily, "forecasts", lambda src: (fcs, {f.symbol: 500.0 for f in fcs}, params, "logreg"))
    monkeypatch.setattr(run_daily, "SAVE_AS_WE_GO", True)
    b = SingleBroker(fail_on="B")
    spreads = []
    run_daily.open_new(b, spreads, b.account(), "x", dry_run=False, today=date.today())
    assert [s.symbol for s in spreads] == ["A", "C"]          # B failed, C still went ahead
    saved = portfolio.load()
    assert [s.symbol for s in saved] == ["A", "C"]            # already on disk, before the run ends


def test_untracked_alpaca_positions_are_adopted_and_count_as_risk(isolated_files):
    b = SingleBroker()
    exp = date.today() + timedelta(days=30)
    sym = f"NVDA{exp:%y%m%d}P00180000"
    b.positions = {sym: (2, 4.5), "XYZ261218C00010000": (-1, 1.0)}
    spreads = []
    run_daily.reconcile(b, spreads, date.today())
    assert len(spreads) == 1                                   # the short leg is reported, not adopted
    s = spreads[0]
    assert (s.symbol, s.kind, s.structure, s.qty, s.long_strike, s.expiry) == ("NVDA", "put", "single", 2, 180.0, exp.isoformat())
    assert s.status == "open" and s.max_loss == 4.5 * 100 * 2   # a single option's risk is what was paid


def test_partial_fills_keep_what_was_filled():
    b = SingleBroker()
    today = date.today()
    s = portfolio.Spread("SPY", "call", "L", "", 500, 500, (today + timedelta(days=30)).isoformat(), 5, 2.0,
                         today.isoformat(), order_id="o1", structure="single")
    b.statuses["o1"], b.filled["o1"] = "expired", 3
    b.positions = {"L": (3, 2.0)}
    run_daily.reconcile(b, [s], today)
    assert s.status == "open" and s.qty == 3
    # a close that only partly fills: the rest stays open with the right quantity
    s.status, s.close_order_id = "closing", "c9"
    b.statuses["c9"], b.filled["c9"] = "expired", 1
    b.positions = {"L": (2, 2.0)}
    run_daily.reconcile(b, [s], today)
    assert s.status == "open" and s.qty == 2


def test_retried_closes_use_a_new_order_id():
    b = SingleBroker()
    today = date.today()
    s = portfolio.Spread("SPY", "call", "L", "", 500, 500, (today + timedelta(days=30)).isoformat(), 1, 2.0,
                         (today - timedelta(days=40)).isoformat(), status="open", structure="single", hold_days=5)
    run_daily.manage_exits(b, [s], today, dry_run=False)
    s.status = "open"            # pretend the close was cancelled and retried a second later
    import time; time.sleep(1.1)
    run_daily.manage_exits(b, [s], today, dry_run=False)
    assert len(b.ids) == 2 and b.ids[0] != b.ids[1]


def test_single_options_count_toward_the_total_risk_limit():
    s = portfolio.Spread("A", "call", "L", "", 100, 100, "2030-01-01", 3, 2.5, "2026-11-01", structure="single")
    assert s.max_loss == 750.0
    d = portfolio.Spread("A", "call", "L", "S", 100, 105, "2030-01-01", 1, 1.5, "2026-11-01", structure="debit")
    c = portfolio.Spread("A", "put", "L", "S", 95, 100, "2030-01-01", 1, 1.5, "2026-11-01", structure="credit")
    assert d.max_loss == 150.0 and c.max_loss == 350.0


def test_holding_days_skip_market_holidays():
    s = portfolio.Spread("A", "call", "L", "", 100, 100, "2030-01-01", 1, 1, "2026-11-25", structure="single")
    # Wed 25 Nov to Mon 30 Nov 2026: Wed, Fri (Thanksgiving Thursday is closed) = 2 trading days
    assert s.trading_days_held(date(2026, 11, 30)) == 2


def test_todays_unfinished_bar_is_dropped_during_market_hours():
    idx = pd.to_datetime(["2026-11-25", "2026-11-27", "2026-11-30"])
    prices = {"A": pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=idx)}
    morning = datetime(2026, 11, 30, 14, 45, tzinfo=timezone.utc)      # 9:45 New York
    assert list(completed_bars(prices, morning)["A"]["close"]) == [1.0, 2.0]
    evening = datetime(2026, 11, 30, 22, 0, tzinfo=timezone.utc)       # 17:00 New York: the bar is final
    assert list(completed_bars(prices, evening)["A"]["close"]) == [1.0, 2.0, 3.0]


def test_stops_ignore_zero_bids_and_very_wide_quotes():
    class Q:
        def __init__(self, bid, ask): self.bid_price, self.ask_price = bid, ask
    assert quote_ok(Q(1.0, 1.1))
    assert not quote_ok(Q(0.0, 1.0))
    assert not quote_ok(Q(0.5, 1.5))     # gap is 100% of the mid
    assert not quote_ok(None)


def test_ai_is_not_paid_for_a_trade_too_small_to_place(monkeypatch, isolated_files):
    from agent import debate

    fcs = [Forecast("A", pd.Timestamp.today(), 0.8)]
    params = _single_params()
    monkeypatch.setattr(run_daily, "forecasts", lambda src: (fcs, {"A": 500.0}, params, "logreg"))
    monkeypatch.setattr(run_daily, "DEBATE", True)   # account 3; account 2's panel has the same pre-check (test_judge_panel)
    calls = []
    monkeypatch.setattr(debate, "review", lambda *a, **k: calls.append(1) or (1.0, "ok"))

    class Tiny(SingleBroker):
        def account(self):
            from agent.broker import Account
            return Account(10_000, 10_000, 10_000, 10_000)   # 1.5 x 2% of $10k = $300 < one $500 option
    b = Tiny()
    run_daily.open_new(b, [], b.account(), "x", dry_run=False, today=date.today())
    assert calls == [] and b.opened == []


def test_charged_failures_are_recorded(tmp_path, monkeypatch):
    from agent.improve.llm import LLMError, Reply, charged_cost
    r = Reply("", "anthropic", "claude-haiku-5-5", 1000, 4000)
    e = LLMError("anthropic reply hit max_tokens", charged=r)
    assert charged_cost(e) is r and charged_cost(RuntimeError("x")) is None


def test_challenger_code_cannot_change_shared_settings():
    from agent.improve.guards import static_check
    code = '''import numpy as np
from agent import strategy
from agent.model import FEATURES
class Challenger:
    def fit(self, data, as_of=None):
        %s
        return self
    def predict_proba(self, rows): return np.zeros(len(rows))
    def forecast(self, rows): return []
'''
    shared = lambda body: [p for p in static_check(code % body) if "shared" in p]  # noqa: E731
    assert shared("strategy.STRATEGY.hold_days = 3")
    assert shared("FEATURES.append('x')")
    assert shared("FEATURES[0] = 'x'")
    assert not shared("self.cols = list(FEATURES)")


def test_weekend_probe_looks_up_real_options_without_ordering(isolated_files):
    b = SingleBroker()
    b.spread_value = lambda l, s, st: 5.1
    rows = run_daily.probe_chains(b, _single_params())
    assert rows and all(r["result"] == "ok" for r in rows) and b.opened == []
