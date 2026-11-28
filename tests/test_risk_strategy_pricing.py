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
    g = check_trade(100_000, 100_000, 0, debit_per_share=1.50)
    assert g.allowed and g.qty == 13          # 13 * 150 = 1950 <= 2000
    assert g.qty * 150 <= 0.02 * 100_000


def test_blocks():
    assert not check_trade(100_000, 100_000, 5, 1.0).allowed
    assert not check_trade(96_900, 100_000, 0, 1.0).allowed       # -3.1% on the day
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
