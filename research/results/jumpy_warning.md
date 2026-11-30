# How early simple warnings notice a jumpy market

Since 2024 the "slide" warning was the fastest with the fewest misses and false alarms: it first fired a median of 26 trading days into a jumpy quarter and missed 0 of 5. It gave a false alarm on 4 days across 7 smooth or flat quarters.

The three warnings, each worked out from that evening's close only:

- **fast moves**: the S&P's daily moves over the last 20 days work out above 15% a year (the same measure that labels a quarter jumpy).
- **slide**: the S&P closed more than 5% below its highest close of the last 60 days.
- **not quiet**: today fails the agreed quiet-day test (`agent.regimes.quiet_flags`).

In a jumpy quarter the table shows the trading day (1 = first day) the warning first fired, or "never". In a smooth or flat quarter it shows how many days the warning was on anyway: those are false alarms.

| Quarter | Label | fast moves | slide | not quiet |
| --- | --- | --- | --- | --- |
| 2024Q1 | smooth | 0 false alarm days | 0 false alarm days | 0 false alarm days |
| 2024Q2 | smooth | 0 false alarm days | 1 false alarm days | 19 false alarm days |
| 2024Q3 | jumpy | day 23 | day 24 | day 17 |
| 2024Q4 | flat | 0 false alarm days | 0 false alarm days | 7 false alarm days |
| 2025Q1 | jumpy | day 2 | day 41 | day 1 |
| 2025Q2 | jumpy | day 1 | day 1 | day 1 |
| 2025Q3 | smooth | 0 false alarm days | 0 false alarm days | 1 false alarm days |
| 2025Q4 | flat | 7 false alarm days | 1 false alarm days | 15 false alarm days |
| 2026Q1 | jumpy | day 61 | day 53 | day 12 |
| 2026Q2 | smooth | 30 false alarm days | 2 false alarm days | 32 false alarm days |
| 2026Q3 | flat | 6 false alarm days | 0 false alarm days | 26 false alarm days |
| 2026Q4 | jumpy | day 26 | day 26 | day 2 |

## 2019-2023 (information only)

These rows are information only: the summary above does not use them.

| Quarter | Label | fast moves | slide | not quiet |
| --- | --- | --- | --- | --- |
| 2019Q1 | smooth | 22 false alarm days | 17 false alarm days | 22 false alarm days |
| 2019Q2 | smooth | 6 false alarm days | 4 false alarm days | 23 false alarm days |
| 2019Q3 | flat | 26 false alarm days | 5 false alarm days | 31 false alarm days |
| 2019Q4 | smooth | 0 false alarm days | 0 false alarm days | 14 false alarm days |
| 2020Q1 | jumpy | day 36 | day 37 | day 21 |
| 2020Q2 | jumpy | day 1 | day 1 | day 1 |
| 2020Q3 | jumpy | day 1 | day 48 | day 1 |
| 2020Q4 | jumpy | day 1 | day 1 | day 1 |
| 2021Q1 | jumpy | day 19 | never | day 19 |
| 2021Q2 | smooth | 0 false alarm days | 0 false alarm days | 8 false alarm days |
| 2021Q3 | flat | 0 false alarm days | 1 false alarm days | 10 false alarm days |
| 2021Q4 | smooth | 30 false alarm days | 1 false alarm days | 36 false alarm days |
| 2022Q1 | jumpy | day 1 | day 12 | day 1 |
| 2022Q2 | jumpy | day 1 | day 7 | day 1 |
| 2022Q3 | jumpy | day 1 | day 1 | day 1 |
| 2022Q4 | jumpy | day 1 | day 1 | day 1 |
| 2023Q1 | jumpy | day 1 | day 1 | day 1 |
| 2023Q2 | smooth | 4 false alarm days | 0 false alarm days | 11 false alarm days |
| 2023Q3 | smooth | 0 false alarm days | 7 false alarm days | 32 false alarm days |
| 2023Q4 | smooth | 11 false alarm days | 18 false alarm days | 34 false alarm days |
