# The earnings rule, checked harder

An earnings report is the day a company tells the public how much money it made in the last three months. The earnings rule skips a stock's new trades on the day before and the day of its own report, because the price can jump either way.

The rule won from all 5 start dates before, but it changed only a few trades, so it could be luck. `research/earnings_wide.py` tests it again from every start day between 28 December 2023 and 29 January 2024, and over the last 6 months.

Run it with `python -m research.earnings_wide`. It writes `research/results/earnings_wide.json` and `earnings_wide.md`.

Verdict:
- **still keep**: it won from at least 60% of counted start days, its average was higher, and the last 6 months were not worse.
- **drop**: it won from fewer than half.
- **needs more data**: anything else.

A start day with fewer than 90% of trades priced from real option prices is marked "estimated" and left out of the count. Nothing here changes live trading.
