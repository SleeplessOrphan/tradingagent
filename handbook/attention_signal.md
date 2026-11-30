# Do Wikipedia page-view spikes help? (`research/attention_signal.py`)

Wikipedia publishes how many people visit each article every day. When the public suddenly rushes to a company's
page, it is often because of big news, and the stock may move in jumps. This study tests one simple rule built on
that: **when a stock's page views spike, the champion does not open new trades (calls or puts) on that stock for
the next 3 trading days.** Trades already open carry on as normal, and other stocks are not affected.

- The page views come from `research/results/crowd_attention.csv`, saved by the loader
  `python -m research.crowd_attention`. If that file is missing, the report just says the loader must run first.
- The **spike number** is a day's views divided by the average of the 28 days before it (1 is a normal day, 3 is
  three times the usual). The study tries two thresholds: **2x** and **3x** the usual views.
- A day's views only count from the **next day**, when Wikipedia publishes them, so the rule never peeks ahead.
  After a spike on day D, new trades are skipped on the 1st, 2nd and 3rd trading day after D (Monday to Friday)
  and allowed again from the 4th. A new spike inside the pause starts the 3 days again.
- Each threshold is judged by the [with-and-without signal test](signal_test.md) from the 5 start dates.
- The report also counts the **spike days since January 2024** for each ticker at 2x and at 3x.

**Running it:** `python -m research.attention_signal` (real prices) or
`python -m research.attention_signal --source synthetic --years 1` (made-up prices, offline, only checks the
plumbing). It writes `research/results/attention_signal.md` (summary, spike counts, then a verdict and one row
per start date for each threshold), plus `attention_signal_2x.json` and `attention_signal_3x.json` with the raw
numbers.
