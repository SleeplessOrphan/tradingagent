"""Review of task #71: posts made after the market has already closed on a half-day session.

The New York Stock Exchange closes early, at 1:00 pm New York time, on the day after Thanksgiving, on Christmas Eve
and on July 3rd (when those are weekdays). Our trades go in near the close, so on those days a post made at 2 pm
came after the market had shut and could not have been acted on until the next trading day. Treating it as usable
the same day would let a later study trade on news before it was public (look-ahead).
"""
import datetime

import pandas as pd
import pytest

from research import trump_posts as tp


def _ny(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="America/New_York")


@pytest.mark.parametrize("posted, expected", [
    ("2024-11-29 14:00", datetime.date(2024, 12, 2)),   # Friday after Thanksgiving, closed at 1 pm -> Monday
    ("2024-12-24 14:00", datetime.date(2024, 12, 26)),  # Christmas Eve, closed at 1 pm; Christmas is a holiday
    ("2025-07-03 14:30", datetime.date(2025, 7, 7)),    # July 3rd, closed at 1 pm; July 4th Friday holiday
    ("2025-11-28 13:30", datetime.date(2025, 12, 1)),   # Friday after Thanksgiving 2025, after the 1 pm close
])
def test_post_after_a_half_day_close_waits_for_next_trading_day(posted, expected):
    assert tp.usable_day(_ny(posted)) == expected


def test_known_by_hides_post_made_after_half_day_close():
    posts = [{"id": "1", "created_at": "2024-11-29T19:00:00Z",  # 2:00 pm New York, market shut at 1 pm
              "content": "Big new Tariffs coming on Monday!", "url": "https://example.org/1"}]
    table = tp.parse(posts)
    assert len(table) == 1
    assert tp.known_by(table, "2024-11-29").empty


def test_morning_post_on_half_day_is_still_usable_same_day():
    # Guard against an over-fix: a 10 am post on a half day was well before the 1 pm close.
    assert tp.usable_day(_ny("2024-11-29 10:00")) == datetime.date(2024, 11, 29)
