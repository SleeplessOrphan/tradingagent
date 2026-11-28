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

    def find_spread(self, idea, spot):
        exp = date.today() + timedelta(days=21)
        return SpreadQuote(f"{idea.symbol}C500", f"{idea.symbol}C525", 500, 525, exp, mid=1.0, natural=1.2)

    def open_spread(self, q, qty, limit, cid):
        self.opened.append((q, qty, limit)); return f"o{len(self.opened)}"

    def close_spread(self, l, s, qty, cid):
        self.closed.append((l, s, qty)); return f"c{len(self.closed)}"


def test_opens_sized_spreads_and_respects_position_cap(monkeypatch):
    fcs = [Forecast(s, pd.Timestamp.today(), 0.7) for s in ["A", "B", "C", "D", "E", "F", "G"]]
    monkeypatch.setattr(run_daily, "forecasts", lambda src: (fcs, {f.symbol: 500.0 for f in fcs}))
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
                         3, 1.0, (today - timedelta(days=10)).isoformat(), order_id="o1")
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
    monkeypatch.setattr(run_daily, "forecasts", lambda src: called.append(1) or ([], {}))
    b = FakeBroker()
    run_daily.open_new(b, [], Account(96_000, 0, 100_000, 0), "x", False, date.today())
    assert not called and not b.opened


def test_dry_run_offline():
    assert run_daily.main(["--dry-run", "--source", "synthetic"]) == 0
