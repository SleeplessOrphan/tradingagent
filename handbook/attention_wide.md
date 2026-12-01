# The page-view rule, tested harder (`research/attention_wide.py`)

The [page-view rule](attention_signal.md) (skip new trades for 3 days after a stock's Wikipedia views reach 2x the
usual) won from 4 of 5 start dates, but by small amounts. This study trades the champion with and without the rule
from **every trading day between 28 December 2023 and 29 January 2024** (21 start days), and once more over only
the **last 6 months**.

- A start day with fewer than 90% of trades priced from real option prices is marked **estimated** and left out
  of the count. The report says how many were left out.
- Verdict: **still keep** if the rule won from at least 60% of counted start days, its average is higher and the
  last 6 months were not worse; **drop** if it won from fewer than half; otherwise **needs more data**.
- Results are saved after every start day, so a run cut short keeps what it finished.

Run it: `python -m research.attention_wide` (needs `research/results/crowd_attention.csv`), or offline with
`python -m research.attention_wide --source synthetic --years 3.5 --first 2024-01-02 --last 2024-01-04`.
It writes `research/results/attention_wide.json` and `attention_wide.md`. It only reports; it never changes live trading.

## The 1.5x run

`python -m research.attention_wide_15` does the same check with the rule set to 1.5 times the usual views (it won
from 5 of 5 start dates in the earlier test, with a bigger gain than 2x). It uses the same code and verdict rules,
and takes `--source`, `--years`, `--first`, `--last` and `--out`. It writes `research/results/attention_wide_1.5x.json`
and `attention_wide_1.5x.md`. The last line of the report compares it with the saved 2x result
(`attention_wide.json`: start days won and last-6-months return for each), or says there is no 2x result yet.
