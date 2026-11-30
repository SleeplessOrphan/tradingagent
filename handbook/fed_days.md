# Pausing before Fed, inflation and jobs days

**What it is:** a study (`research/fed_days.py`) that asks: if the champion skips opening new trades on the day before,
and the day of, a big announcement, does it do better?

- **Fed day:** the Federal Reserve announces whether interest rates go up, down or stay.
- **CPI release:** the monthly inflation report (how fast prices rise).
- **Jobs report:** the monthly count of new jobs and the unemployment rate.

The dates come from the list we already store (`agent/event_dates.json`), published about a year ahead, so the study
never uses knowledge from the future.

**Run it:** `python -m research.fed_days --source synthetic --years 1` (practice run) or `--source auto` (real prices).

It tests three versions (Fed days only, inflation and jobs only, all three) from the 5 start dates and writes
`research/results/fed_days.md`. Each version gets a verdict: keep, drop or needs more data. This is research only;
live trading is not changed.
