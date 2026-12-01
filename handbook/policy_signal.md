# Do tariff and chip announcements help? (`research/policy_signal.py`)

Tariff and chip export news can move NVDA and the whole market. This study asks: would the champion have done
better if it had skipped new trades for a short while after such news?

Two rules are tested, each against the plain champion from the 5 start dates:

- **Tariff rule:** after a *major* tariff announcement, skip new trades on every stock for 2 trading days. Major
  means a presidential document, or a title mentioning Section 232, Section 301, "reciprocal" or "tariff". Routine
  anti-dumping, countervailing duty and five-year (sunset) review notices, and "hours of duty" style notices, are
  not major. (About 300 notices a quarter match the word "tariff" or "duty", nearly one a day, which used to stop
  the champion trading.)
- **Chips rule:** after a chip export announcement, skip new trades on chip makers (NVDA, AMD and a few more) for 2 trading days.

An announcement only counts from the day the Federal Register printed it, never from the earlier signing day, so
the study never peeks into the future. Trades already open are left alone.

Run it with `python -m research.policy_signal`. It reads `research/results/policy_news.csv` (fetching it first
if it is missing) and writes `research/results/policy_signal.md` with a two-sentence summary, then a verdict
(keep, drop or needs more data) and 5 start-date rows for each rule. With no announcements it says so and the
verdict is "needs more data".
