# Do Trump's posts about tariffs and chips help? (`research/trump_signal.py`)

Posts about tariffs and chips can move NVDA and the whole market within minutes. This study asks: would the
champion have done better if it had skipped some new trades around such posts?

Three rules are tested, each against the plain champion from the 5 start dates:

- **Tariff rule:** skip new trades on every stock on the usable day of a tariff post and the next trading day.
- **Chips rule:** the same, but only for chip makers (NVDA, AMD and a few more), after a chips post.
- **Busy-day rule:** skip all new trades on a day with 3 or more posts on our topics.

A post counts from its "usable day", the first trading day we could have acted on it. A post made after
3:30 pm New York time (or on a weekend) counts from the next trading day, never the same day, so the study never
peeks ahead. Trades already open are left alone.

Run it with `python -m research.trump_signal`. It reads `research/results/trump_posts.csv` (fetching it first if
missing) and writes `research/results/trump_signal.md` with a two-sentence summary, then a verdict (keep, drop or
needs more data) and 5 start-date rows for each rule. With no posts it says so and the verdict is "needs more data".

The report is saved again after each rule, so a run that gets cut off still leaves what it found (rules not yet
run say "Not run yet"). If one rule breaks, the report names it and the kind of error, and the other rules carry
on. Before the verdicts, a table shows how many tariff, chips and busy-day posts fall in each start date's test
period, and each rule's section says how many trades it changed.
