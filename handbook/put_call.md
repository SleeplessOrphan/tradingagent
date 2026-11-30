# Put/call ratio (Cboe)

Cboe, the options exchange, publishes for free how many puts and calls were bought each day. A put is a bet that a
price falls; a call is a bet that it rises. The put/call ratio is puts per call.

`python -m research.put_call` downloads January 2024 to today and saves `research/results/put_call.csv` and a
plain-English `put_call.md` with the 10 biggest spikes. If Cboe can't be reached, the report says so instead of failing.

Each day's figures are final only after the close, so every row has a **public date** (the next trading day). Studies
must read the table with `known_by(table, day)`, which hides rows not yet public. The **spike** is the day's
equity-only ratio divided by its average over the 20 days before it.

This is only the loader; testing it as a trading signal comes later.
