# Pausing new trades when the market turns jumpy

**What it is:** a study (`research/jumpy_switch.py`) that asks: if the champion stops opening new trades while a
"jumpy market" warning is on, does it do better?

It uses the three warnings from the earlier [jumpy-warning study](jumpy_warning.md), each worked out from the
S&P 500's (SPY) closing prices up to that evening only, so it never uses prices from the future:

- **fast moves:** the S&P's daily moves over the last 20 trading days work out above 15% a year.
- **slide:** the S&P closed more than 5% below its highest close of the last 60 trading days.
- **not quiet:** the day fails the agreed quiet-day test (above its 50-day average, higher than 20 days ago,
  and moves below 15% a year).

**The switch:** on any evening the warning is on, the champion skips all new trades the next morning. Trades
already open carry on as usual (they are never closed early). New trades start again on the first evening the
warning is off.

**Run it:** `python -m research.jumpy_switch --source synthetic --years 1` (practice run) or `--source auto`
(real prices).

It tests each warning from the 5 start dates and writes one report, `research/results/jumpy_switch.md`. The
report starts with a two-sentence summary, writes each switch rule in plain words, then gives each warning a
verdict (keep, drop or needs more data) with its 5 start-date rows. This is research only; live trading is not
changed.
