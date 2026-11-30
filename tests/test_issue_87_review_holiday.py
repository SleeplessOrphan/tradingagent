"""A tariff post usable on the Friday before a Monday holiday must also pause the next trading day (Tuesday)."""
import pandas as pd

from research.trump_signal import PostPause


class FC:
    symbol = "SPY"


def test_pause_covers_next_trading_day_after_holiday():
    table = pd.DataFrame({"posted_at": [pd.Timestamp("2024-05-24 10:00", tz="America/New_York")],
                          "text": ["tariffs"], "url": [""], "topic": ["tariff"],
                          "usable_day": [pd.Timestamp("2024-05-24")], "id": ["1"]})
    p = PostPause(table, "tariff")
    assert p.adjust(0, "2024-05-24", FC()) is None
    # 2024-05-27 is Memorial Day (market closed), so Tuesday 05-28 is the next trading day.
    assert p.adjust(1, "2024-05-28", FC()) is None
