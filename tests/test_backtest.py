from dataclasses import replace

from agent.backtest import run_backtest
from agent.config import BACKTEST


def test_backtest_runs_and_scores(prices):
    bt = replace(BACKTEST, years=1.0)
    res = run_backtest(prices, bt=bt)
    for key in ("accuracy", "total_return", "max_drawdown", "trades"):
        assert key in res["full"]
    assert res["full"]["max_drawdown"] <= 0
    assert res["locked"]["forecasts"] > 0
    # no trade ever risks more than 2% of starting equity (equity only shrinks it further in a loss)
    t = res["_trades"]
    if len(t):
        assert ((t["entry_price"] * 100 * t["qty"]) <= 0.02 * res["_curve"].max() + 1e-6).all()


def test_style_switching_runs_every_selector(prices):
    from agent import styles

    bt = replace(BACKTEST, years=1.0)
    for name in ("fixed_short", "rule_trend", "trend_smooth_calm", "trend_cut60", "trailing_20", "learned", "struct_trailing"):
        sw = styles.make(name)
        sw.selector = {**sw.selector, "min_trades": 1, "min_samples": 10}
        res = run_backtest(prices, bt=bt, switch=sw)
        assert "total_return" in res["full"] and sw.done, name   # paper trades finished
        assert sum(sw.chosen.values()) > 0
        t = res["_trades"]
        if len(t):
            assert set(t["style"]) <= set(sw.styles)
    assert set(sw.chosen) <= {"single", "debit", "credit"}


def test_overlays_skip_flip_and_earnings_tickets(prices):
    from agent import overlays

    bt = replace(BACKTEST, years=1.0)
    w = overlays.WorstSelf(skip_above=0.5, flip_above=0.55, min_samples=20)
    res = run_backtest(prices, bt=bt, overlay=w)
    assert "total_return" in res["full"] and w.known            # outcomes were learned from
    e = overlays.EarningsTickets(0.01, days_before=30, only=True)
    res = run_backtest(prices, bt=bt, overlay=e)
    t = res["_trades"]
    assert e.tickets > 0 and (len(t) == 0 or set(t["style"]) == {"extra"})
    if len(t):
        assert set(t["structure"]) == {"single"}
