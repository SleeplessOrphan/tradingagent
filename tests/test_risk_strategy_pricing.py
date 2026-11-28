import dataclasses

import pandas as pd
import pytest

from agent.config import RISK
from agent.model import Forecast
from agent.pricing import bs_price, vertical_price
from agent.risk import check_trade, daily_loss_hit, must_close
from agent.strategy import decide, round_strikes


def test_risk_limits_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        RISK.max_risk_per_trade_pct = 0.5


def test_sizing_caps_risk_at_two_percent():
    g = check_trade(100_000, 100_000, 0, max_loss_per_share=1.50)
    assert g.allowed and g.qty == 13          # 13 * 150 = 1950 <= 2000
    assert g.qty * 150 <= 0.02 * 100_000


def test_strategy_cannot_exceed_contest_ceilings():
    from agent.config import STRATEGY
    from agent.strategy import exit_reason, resolve
    p, problems = resolve({"risk_per_trade_pct": 0.5, "max_open_positions": 99, "daily_loss_stop_pct": 0.5,
                           "structure": "naked", "bogus": 1})
    assert p.risk_per_trade_pct == RISK.max_risk_per_trade_pct and p.max_open_positions == RISK.max_open_positions
    assert p.daily_loss_stop_pct == RISK.daily_loss_stop_pct and p.structure == "debit"
    assert len(problems) == 5
    g = check_trade(100_000, 100_000, 0, 1.0, params=p, risk_pct=0.9)   # asking for 90% still gets <= 5%
    assert g.qty * 100 <= RISK.max_risk_per_trade_pct * 100_000
    # total risk across open spreads is capped too
    assert not check_trade(100_000, 100_000, 1, 1.0, params=p, open_risk=0.25 * 100_000).allowed
    assert resolve(None)[0] == STRATEGY


def test_credit_spreads_and_exits():
    from agent.strategy import exit_reason, max_loss_per_share, resolve
    d = pd.Timestamp("2025-01-02")
    p, _ = resolve({"structure": "credit", "strike_offset_pct": 0.02, "spread_width_pct": 0.02})
    bull = decide(Forecast("SPY", d, 0.70), 500, p)
    assert bull.kind == "put" and bull.short_strike_target == 490 and bull.long_strike_target < 490
    bear = decide(Forecast("SPY", d, 0.30), 500, p)
    assert bear.kind == "call" and bear.short_strike_target == 510 and bear.long_strike_target > 510
    lk, sk = round_strikes(bull, 500)
    assert lk < sk
    assert max_loss_per_share("credit", 1.0, 10.0) == 9.0 and max_loss_per_share("debit", 1.0, 10.0) == 1.0
    assert exit_reason("credit", 2.0, 0.9, 10.0, 0.5, None) == "profit target"
    assert exit_reason("debit", 2.0, 0.9, 10.0, None, 0.5) == "stop loss"
    assert exit_reason("debit", 2.0, 2.1, 10.0, 0.5, 0.5) is None
    only_up, _ = resolve({"direction": "long_only"})
    assert decide(Forecast("SPY", d, 0.30), 500, only_up) is None


def test_blocks():
    assert not check_trade(100_000, 100_000, 5, 1.0).allowed
    assert not check_trade(96_900, 100_000, 0, 1.0).allowed       # -3.1% on the day (default strategy stop 3%)
    assert not check_trade(100_000, 100_000, 0, 30.0).allowed     # one spread > 2%
    assert not check_trade(100_000, 100_000, 0, 1.0, already_holding_symbol=True).allowed
    assert daily_loss_hit(97_000, 100_000) and not daily_loss_hit(97_500, 100_000)


def test_must_close():
    assert must_close(2, 0, 5) == "near expiry"
    assert must_close(10, 5, 5) == "holding period over"
    assert must_close(10, 2, 5) is None


def test_decide():
    d = pd.Timestamp("2025-01-02")
    assert decide(Forecast("SPY", d, 0.65), 500).kind == "call"
    assert decide(Forecast("SPY", d, 0.30), 500).kind == "put"
    assert decide(Forecast("SPY", d, 0.52), 500) is None
    idea = decide(Forecast("SPY", d, 0.65), 500)
    lk, sk = round_strikes(idea, 500)
    assert lk == 500 and sk == 525


def test_pricing_sane():
    c = bs_price(100, 100, 30 / 365, 0.04, 0.2, "call")
    p = bs_price(100, 100, 30 / 365, 0.04, 0.2, "put")
    assert 1 < c < 4 and 1 < p < 4
    v = vertical_price(100, 100, 105, 30 / 365, 0.04, 0.2, "call")
    assert 0 < v < 5
    assert vertical_price(120, 100, 105, 0, 0.04, 0.2, "call") == 5


def test_credit_spreads_default_to_50pct_profit_take_and_2x_credit_stop():
    from agent.strategy import exit_reason, resolve

    p, _ = resolve({"structure": "credit"})
    assert p.profit_take_pct == 0.5 and p.credit_stop_multiple == 2.0
    assert resolve({"structure": "credit", "profit_take_pct": None})[0].profit_take_pct is None   # can be turned off
    assert resolve({"structure": "debit"})[0].profit_take_pct is None                           # debit unchanged
    # credit 1.00 on a 5-wide spread: stop once it costs 3.00 to buy back (loss = 2x credit)
    assert exit_reason("credit", 1.0, 2.9, 5.0, 0.5, None, 2.0) is None
    assert exit_reason("credit", 1.0, 3.0, 5.0, 0.5, None, 2.0) == "stop loss"
    assert exit_reason("credit", 1.0, 0.5, 5.0, 0.5, None, 2.0) == "profit target"
    assert exit_reason("debit", 1.0, 0.0, 5.0, None, None, 2.0) is None                        # credit-only rule
