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


def test_earnings_tickets_pay_the_earnings_premium():
    import pandas as pd
    from agent.model import Forecast
    from agent.overlays import EarningsTickets
    e = EarningsTickets()
    e.moves = {"AAPL": [(pd.Timestamp("2025-01-30"), 0.06)]}
    fc = Forecast("AAPL", pd.Timestamp("2025-04-29"), 0.6)
    assert e.entry_vol(fc, 0.25, 10) > 0.43          # ~ sqrt(0.25^2 + 0.06^2 * 36.5)
    assert e.entry_vol(Forecast("AAPL", pd.Timestamp("2025-01-01"), 0.6), 0.25, 10) > 0.25   # default move


def test_shadow_tracks_forward_test(tmp_path):
    import pandas as pd
    from agent import shadow
    start = str((pd.Timestamp.today() - pd.Timedelta(days=60)).date())
    r = shadow.run("synthetic", start=start, tracks=["v7"], out=tmp_path / "shadow.json")
    t = r["tracks"][0]
    assert not t["error"] and t["curve"][0][0] >= start and (tmp_path / "shadow.json").exists()
    future = shadow.run("synthetic", start="2999-01-01", tracks=["v7"], out=tmp_path / "s2.json")
    assert future["tracks"] == [] and "note" in future


def test_skim_moves_monthly_profit_into_spy(prices):
    from agent.config import STRATEGY
    bt = replace(BACKTEST, years=1.0)
    st = replace(STRATEGY, up_threshold=0.5, down_threshold=0.5)     # trade often so some months make money
    base = run_backtest(prices, bt=bt, strategy=st)
    res = run_backtest(prices, bt=bt, strategy=st, skim=1.0)
    sk = res["skim"]
    assert base["skim"] is None and sk["rate"] == 1.0
    assert sk["skimmed"] >= 0 and abs(sk["agent_end"] + sk["pot_end"] - res["_curve"].iloc[-1]) < 0.02
    if sk["skimmed"] > 0:
        assert sk["pot_end"] > 0
