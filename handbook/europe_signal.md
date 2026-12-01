# Europe opening-gap test

**What it asks:** when Europe's stock markets open sharply up or down before the US opens, should the champion hold back some new trades?

The "opening gap" is how far a market's first price of the day is above or below yesterday's close. Europe opens hours before the US, so we can see its gap before we place a trade.

**The two rules tested** (each from the same 5 start dates as every other test):

1. Skip new **calls** on a "big-up" day (Europe's gap is in the top 10% of the last 250 trading days).
2. Skip new **puts** on a "big-down" day (the bottom 10%).

Trades already open are left alone. Only earlier days are used to decide what counts as "big", so nothing from the future leaks in.

**Run it:** `python -m research.europe_signal` (add `--source synthetic` for an offline practice run).

**Where to read the answer:** `research/results/europe_signal.md` (summary first, then each rule with its verdict). The gaps it used are saved in `research/results/europe_gaps.csv`. If the price download fails, the report says so and the verdict is "needs more data".
