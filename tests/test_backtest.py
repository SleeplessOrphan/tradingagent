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
