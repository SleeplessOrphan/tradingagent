# Do Congress trades help? (`research/politician_signal.py`)

Members of Congress must publish their stock trades, often weeks after making them. This study tests one simple
rule built on that: **look at the trades published in the last 30 days for a stock. If there were more buys than
sells, the champion does not open new put trades (bets that the stock will fall) on it. If there were more sells
than buys, it does not open new call trades (bets that it will rise).** With equal buys and sells, or none, nothing
changes. Trades are counted, not dollars.

- The trades come from `research/results/politician_trades.csv`, saved by the loader
  `python -m research.politician_trades`. If that file is missing, the report just says the loader must run first.
- A trade counts only from its **published date**, the day it became public, even if it was made weeks earlier.
  The publication day and the 29 days after it count; from day 31 it no longer does.
- The rule is judged by the [with-and-without signal test](signal_test.md) from the 5 start dates.
- Before the verdict, the report gives the number of **published trades for our 5 trading tickers since January
  2024** and the **typical delay** (the median) between a trade and its publication. With fewer than 5 such trades
  the verdict is always "needs more data", whatever the numbers say.

**Running it:** `python -m research.politician_signal` (real prices) or
`python -m research.politician_signal --source synthetic --years 1` (made-up prices, offline, only checks the
plumbing). It writes `research/results/politician_signal.md` (summary, trade count, delay, verdict, trades changed,
one row per start date) and `politician_signal.json`.
