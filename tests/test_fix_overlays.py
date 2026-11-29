"""The add-ons aimed at the weak stretches: trend check, stop streak, self-check, S&P call when idle."""
from types import SimpleNamespace as NS

import pandas as pd

from agent.model import Forecast
from agent.overlays import Chain, IdleIndexCall, SelfCheck, StopStreak, TrendCheck

D0, D1 = pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-03")


def rows(**cols):
    return pd.DataFrame([cols])


def test_trend_check_skips_calls_below_the_50_day_average():
    o = TrendCheck()
    fc = Forecast("AAPL", D0, 0.6)
    o.observe(0, D0, [fc], rows(gap_sma50=-0.01))
    assert o.adjust(1, D1, fc) is None and o.skipped == 1
    o.observe(1, D0, [fc], rows(gap_sma50=0.01))
    assert o.adjust(2, D1, fc) is fc


def test_stop_streak_pauses_only_after_two_stops_in_a_row():
    o = StopStreak(2, 10)
    fc = Forecast("MSFT", D0, 0.6)
    o.on_close(NS(symbol="MSFT", reason="stop loss", style=""), 5)
    assert o.adjust(6, D1, fc) is fc
    o.on_close(NS(symbol="MSFT", reason="stop loss", style=""), 7)
    assert o.adjust(8, D1, fc) is None
    assert o.adjust(17, D1, fc) is fc
    o.on_close(NS(symbol="MSFT", reason="stop loss", style=""), 20)
    o.on_close(NS(symbol="MSFT", reason="holding period over", style=""), 21)
    o.on_close(NS(symbol="MSFT", reason="stop loss", style=""), 22)
    assert o.adjust(23, D1, fc) is fc


def test_self_check_skips_a_stock_with_mostly_wrong_recent_calls():
    o = SelfCheck(window=20, min_right=0.45, min_known=10)
    for k in range(12):
        d = D0 + pd.Timedelta(days=k)
        o.observe(k, d, [Forecast("AAPL", d, 0.6)], rows(y=0.0, label_date=d + pd.Timedelta(days=1)))
    later = D0 + pd.Timedelta(days=30)
    o.observe(40, later, [], pd.DataFrame(columns=["y", "label_date"]))
    assert o.adjust(41, later, Forecast("AAPL", later, 0.6)) is None
    assert o.adjust(41, later, Forecast("MSFT", later, 0.6)) is not None


def test_idle_index_call_only_when_nothing_of_ours_is_open():
    o = IdleIndexCall("SPY")
    from agent.strategy import StrategyParams
    o.setup(StrategyParams(), pd.DataFrame({"date": [D0], "mk_breadth": [0.8], "mk_vix": [15.0]}))
    o.open_trades = [NS(style="")]
    assert o.extra(0, D1, [Forecast("AAPL", D0, 0.55)]) == []
    o.open_trades = [NS(style="extra")]
    out = o.extra(1, D1, [Forecast("AAPL", D0, 0.55)])
    assert len(out) == 1 and out[0][0].symbol == "SPY"


def test_chain_passes_open_trades_and_stops_at_first_skip():
    c = Chain(TrendCheck(), StopStreak())
    fc = Forecast("AAPL", D0, 0.6)
    c.observe(0, D0, [fc], rows(gap_sma50=-0.05))
    assert c.adjust(1, D1, fc) is None and c.skipped == 1


def test_quiet_days_and_sector_filter():
    import numpy as np
    from agent.overlays import QuietSectors, quiet_days
    dates = pd.bdate_range("2024-01-01", periods=120)
    calm = 100 * np.cumprod(np.full(120, 1.001))
    data = pd.DataFrame({"date": dates, "symbol": "SPY", "close": calm})
    q = quiet_days(data)
    assert not q.iloc[10] and q.iloc[-1]
    o = QuietSectors()
    from agent.strategy import StrategyParams
    o.setup(StrategyParams(), data)
    assert o.adjust(0, dates[-1], Forecast("XLE", dates[-1], 0.6)) is not None
    assert o.adjust(0, dates[5], Forecast("XLE", dates[5], 0.6)) is None
    assert o.adjust(0, dates[5], Forecast("AAPL", dates[5], 0.6)) is not None


def test_quiet_hold_stop_sells_on_a_fall_and_waits():
    import pandas as pd
    from types import SimpleNamespace
    from agent.overlays import QuietIndexHold
    ov = QuietIndexHold(n=3, stop=0.03)
    days = pd.bdate_range("2024-01-01", periods=6)
    ov.on = pd.Series(True, index=days)
    ov.px = pd.Series([100, 102, 101, 98.5, 99, 100.0], index=days)
    ov.held_from = days[0]
    t = SimpleNamespace(style="extra", symbol="SPY", entry_date=days[0])
    assert not ov.should_exit(t, 2, days[3])      # 101 is within 3% of 102
    assert ov.should_exit(t, 4, days[4])          # 98.5 is 3.4% under 102
    assert ov.stopped and ov.stops == 1


def test_form_switch_needs_slump_and_rising_market_two_month_ends():
    import numpy as np
    import pandas as pd
    from agent.overlays import FormSwitch
    from agent.strategy import StrategyParams
    days = pd.bdate_range("2023-01-02", "2024-12-31")
    spy = pd.Series(np.linspace(300, 450, len(days)), index=days)          # steadily rising S&P
    eq = pd.Series(100_000.0, index=days)
    eq.loc["2024-03-01":] = np.linspace(100_000, 90_000, len(eq.loc["2024-03-01":]))  # a slump from March 2024
    data = pd.DataFrame({"date": days, "symbol": "SPY", "close": spy.values})
    ov = FormSwitch()
    ov.base_curve = eq
    ov.setup(StrategyParams(), data)
    assert not ov._on(pd.Timestamp("2024-03-15"))     # one losing month-end is not enough
    assert ov._on(pd.Timestamp("2024-07-15"))         # slump for 3+ months, S&P rising, 2 month-ends in a row
    assert ov.switches >= 1
