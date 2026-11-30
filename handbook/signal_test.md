# The with-and-without signal test

Every new signal (a clue like insider buying or Google searches) is judged the same way, so the verdicts can be compared.

**How it works.** The champion trades from each of the 5 start dates (2, 4, 9, 17 and 24 January 2024) twice: once
as normal, once with the signal switched on. For each start date it records both returns, the S&P 500's return, the
worst dip of each, the number of trades and how many trades were priced from real option prices.

**The verdict**

- **keep**: the signal wins from at least 3 of the 5 start dates, its average return is higher, and every run is "real"
  (90% or more of trades priced from real option prices).
- **drop**: it wins from 1 or fewer start dates, or its average return is lower.
- **needs more data**: anything else, for example a run below 90% real prices, or a signal that changed fewer than
  5 trades in total. Such a run can never be "keep", and the report says why.

**Running it** (a study supplies a function that makes a fresh signal each time):

```python
from research.signal_test import compare
compare(lambda: MySignal(), "my_signal", source="auto")
```

Results are written to `research/results/<name>.json` and `<name>.md`. The Markdown opens with a two-sentence summary,
then a table with one row per start date, then a "what this means" paragraph.

With `source="synthetic"` (made-up prices, for checking the plumbing offline) the test uses the simple baseline model
and trades on any lean, because the champion hardly trades on random prices and there would be nothing to compare.
A made-up run can never be "keep".
