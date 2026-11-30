# Signal verdicts: every signal on one page

Each signal test (Fed days, Wikipedia views, Congress trades and so on) writes its own report. The page
`research/results/signal_verdicts.md` puts all their verdicts side by side, so you can see at a glance which ideas
were kept and which were dropped.

**How to read it**

- The first two sentences say how many signals have been tested and how many were kept.
- One line explains the three verdicts: **keep** (it helped and can be used), **needs more data** (not clear yet)
  and **drop** (it did not help). The rules behind them are in [signal_test.md](signal_test.md).
- The table has one row per signal, kept ones first, then "needs more data", then dropped ones:
  - **Start dates won**: from how many of the 5 start dates the champion did better with the signal than without
    it (a tie is not a win).
  - **Average change (pp)**: the return with the signal minus the return without it, averaged over the start
    dates, in percentage points. -2.0 means 2 points lower, for example 10% instead of 12%. 0.0 means no real
    difference.
  - **Lowest real-priced share**: the smallest share of trades priced from real option prices in any of its runs.
    It must be 90% or more for a result to count as real; anything lower is marked "(below 90%)".
  - **Report**: a link to that signal's own, more detailed report. If that report has not been saved yet, the link
    is marked "(not saved yet)".

If no signal has been tested yet, the page says so.

**Making the page**

```
python -m research.signal_verdicts
```

It only reads the saved results in `research/results/` (it runs no backtests), and skips files from other studies.
It also writes `signal_verdicts.json` with the same numbers. For testing, `--results-dir` picks another folder of
results and `--out` writes the page somewhere else.
