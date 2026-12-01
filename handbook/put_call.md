# Put/call ratio (Cboe)

Cboe, the options exchange, publishes for free how many puts and calls were bought each day. A put is a bet that a
price falls; a call is a bet that it rises. The put/call ratio is puts per call.

`python -m research.put_call` downloads January 2024 to today and saves `research/results/put_call.csv` and a
plain-English `put_call.md` with the 10 biggest spikes. If Cboe can't be reached, the report says so instead of failing.

Each day's figures are final only after the close, so every row has a **public date** (the next trading day). Studies
must read the table with `known_by(table, day)`, which hides rows not yet public. The **spike** is the day's
equity-only ratio divided by its average over the 20 days before it.

## Where the numbers come from

- **Old archive files** (`totalpc.csv`, `equitypc.csv`): tried first, but they stop in 2019, so they can't cover 2024.
  If that is all we find, the report says the files stop before January 2024 and gives their last day.
- **Cboe's daily market statistics page**: one answer per trading day, fetched one day at a time from January 2024 to
  yesterday with a pause between requests. It picks the "TOTAL PUT/CALL RATIO" and "EQUITY PUT/CALL RATIO" entries and
  ignores the rest. Days without both are skipped and counted. After 10 bad days in a row it stops and says so.

The report always names the source used, the dates it covered and, if nothing worked, why in plain words.

This is only the loader; testing it as a trading signal comes later.
