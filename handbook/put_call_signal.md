# Do spikes in put buying help? (`research/put_call_signal.py`)

A put is a bet that a price will fall; a call is a bet that it will rise. The put/call ratio is how many puts
traders bought for each call. A spike is a day when that ratio jumps to 1.5 times its recent average or more.

Two rules are tested against the plain champion from the 5 start dates. Each lasts 2 trading days from the day
the figures became public (the day after they were measured):

- **Follow the fear:** skip the champion's new call trades.
- **Bet against the fear:** skip its new put trades.

Trades already open are left alone. Run it with `python -m research.put_call_signal`. It reads
`research/results/put_call.csv` (it never runs the loader) and writes `research/results/put_call_signal.md` with a
two-sentence summary, a verdict (keep, drop or needs more data) and 5 start-date rows per rule. With no data it
says the loader has no data yet and the verdict is "needs more data".
