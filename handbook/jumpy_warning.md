# Early warnings for jumpy markets

Run `python -m research.jumpy_warning` to write `research/results/jumpy_warning.md` (and `.json`).

A quarter is only called jumpy once it is over, but a switch has to act while it is happening. This study tests
three simple warnings that use only that evening's close:

- **fast moves**: the S&P's daily moves over the last 20 days work out above 15% a year.
- **slide**: the S&P is more than 5% below its highest close of the last 60 days.
- **not quiet**: the agreed quiet-day test says today is not quiet.

For each quarter since 2024 Q1 the report shows, in a jumpy quarter, the trading day the warning first fired
(or "never"); in a smooth or flat quarter, how many days it fired anyway (false alarms). 2019-2023 rows are
shown for information only. The report opens with a two-sentence summary of the best warning.

Next step: [pausing new trades when a warning is on](jumpy_switch.md) tests whether acting on these warnings helps.
