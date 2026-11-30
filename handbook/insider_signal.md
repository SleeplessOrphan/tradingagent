# Does insider buying help? (`research/insider_signal.py`)

When a company's own directors or officers buy its shares, they may know something good is coming. This study
tests one simple rule built on that idea: **for 30 days after an insider purchase becomes public, the champion
does not open new put trades (bets that the stock will fall) on that stock.** Call trades (bets that it will rise)
are never touched.

- The purchases come from `research/results/insider_buys.csv`, saved by the loader `python -m research.insider_buys`
  (see [insider_buys.md](insider_buys.md)). If that file is missing, the report just says the loader must run first.
- A purchase counts only from its **filing date**, the day it became public, even if the trade happened weeks
  earlier. The filing day and the 29 days after it are blocked.
- The rule is judged by the [with-and-without signal test](signal_test.md) from the 5 start dates.
- Before the verdict, the report counts the **qualifying purchases**: those for our 5 trading tickers filed since
  January 2024. With fewer than 5, the verdict is always "needs more data", whatever the numbers say.

**Running it:** `python -m research.insider_signal` (real prices) or
`python -m research.insider_signal --source synthetic --years 1` (made-up prices, offline, only checks the plumbing).
It writes `research/results/insider_signal.md` (summary, purchase count, verdict, trades changed, one row per start
date) and `insider_signal.json`.
