# Which trades used estimated option prices

A result only counts as "real" when at least 90% of its trades were priced from real option prices. Some older
techniques fall short (for example, spreads are always estimated today). `research/missing_prices.py` lists exactly
which trades are affected, so we know how many option contracts we would have to buy prices for before spending any
money.

Run it with `python -m research.missing_prices` (add `--only v7,cut60_skip55` to pick techniques). It replays each
technique once from 2 January 2024 and writes:

- `research/results/missing_prices.csv`: one row per estimated trade (technique, ticker, dates, call or put, strike, expiry, single or spread).
- `research/results/missing_prices.md`: a short summary, then per technique the real and estimated counts, the split by ticker and style, and how many distinct contracts are missing.

If one replay fails, its section says so in plain words and the others carry on. Nothing is bought or downloaded.
