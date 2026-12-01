# Idle money report

The champion is far behind the S&P 500. This report checks one likely reason: most of the money sits unused.

- An **open trade** is a trade that has been entered and not yet closed.
- Money is **tied up** when it has been spent on the options in open trades, shown as a share of the account.

Run it with `python -m research.idle_money`. It only reads the saved replay in `scores/champion_backtest/`,
runs no backtest and needs no internet. The result is `research/results/idle_money.md`: the share of days with
no open trade, the average number of open trades, the average share tied up, the busiest day, and one row per
quarter from 2024 Q1.
