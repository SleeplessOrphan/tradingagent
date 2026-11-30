# Earnings days

**What it is:** a study (`research/earnings_days.py`) that asks: if the champion skips opening new trades on a stock
around that stock's own earnings report, does it do better? An earnings report is a company's results for the last
three months, and the share price can jump when it comes out.

- Version 1 skips the day before the report and the day of the report.
- Version 2 skips from 3 trading days before to 1 trading day after.

SPY and QQQ (funds have no earnings report) and trades already open are never touched. A report date only counts once it
is within 20 trading days ahead, the same rule the live features use, so nothing peeks into the future.

**Run it:** `python -m research.earnings_days --source synthetic --years 1` (practice run) or `--source auto` (real prices).

**Where to look:** `research/results/earnings_days.md` (summary, then both versions with their 5 start-date rows) and
`research/results/earnings_days_dates.csv` (every date used since January 2024, so you can check them). If no dates can be
loaded, the report says so and the verdict is "needs more data". Research only; nothing live changes.
