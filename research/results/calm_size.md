# Bigger bets only while the market is calm

The best version was the fast moves warning with 3% bets on calm days, and its verdict is needs more data. It changed the champion's average return by +65.7 percentage points compared with the plain champion.

## slide warning, 3% bets

This version failed (the run stopped with a RuntimeError), so it has no result. The other versions carried on.

## slide warning, 4% bets

- **Measure:** how far the S&P (SPY) closed below its highest close of the last 60 trading days.
- **Threshold:** more than 5% below that high.
- **Calm days (no warning):** each trade risks 4% of the account.
- **Warned days (warning is on):** each trade risks the champion's own size, as usual.
- **Safety:** the warning only uses S&P closes up to that evening, and every trade still passes the normal risk gate (never above 5% per trade).

Verdict: drop. The bigger size beat the champion's own size from 0 of 5 start dates (it needs at least 3 to be kept), so it is not helping.

| Start date | Return without | Return with | Worst dip without | Worst dip with | Trades changed |
| --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 93.6% | 49.1% | -21.0% | -62.0% | 254 |
| 2024-01-04 | 102.7% | 69.0% | -20.0% | -61.8% | 253 |
| 2024-01-09 | 57.5% | -24.6% | -22.2% | -64.5% | 256 |
| 2024-01-17 | 52.4% | -24.0% | -18.8% | -57.5% | 250 |
| 2024-01-24 | 52.8% | -22.5% | -19.8% | -61.2% | 245 |

## fast moves warning, 3% bets

- **Measure:** how big the S&P's (SPY) daily moves were over the last 20 trading days, worked out as a yearly figure.
- **Threshold:** above 15% a year.
- **Calm days (no warning):** each trade risks 3% of the account.
- **Warned days (warning is on):** each trade risks the champion's own size, as usual.
- **Safety:** the warning only uses S&P closes up to that evening, and every trade still passes the normal risk gate (never above 5% per trade).

Verdict: needs more data. The bigger size beat the champion's own size from 5 of 5 start dates, but its worst dip reached -47.1%, deeper than the 30% allowed.

| Start date | Return without | Return with | Worst dip without | Worst dip with | Trades changed |
| --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 93.6% | 210.4% | -21.0% | -46.3% | 208 |
| 2024-01-04 | 97.0% | 219.7% | -20.2% | -46.3% | 197 |
| 2024-01-09 | 55.9% | 105.8% | -22.4% | -44.9% | 204 |
| 2024-01-17 | 55.7% | 82.6% | -18.8% | -44.0% | 200 |
| 2024-01-24 | 52.4% | 64.9% | -19.8% | -47.1% | 203 |

A version is kept only if it wins from at least 3 of the 5 start dates, its average return is higher, every run priced at least 90% of its trades from real option prices, and no worst dip is deeper than 30%. Bigger bets change how much we risk, not which trades happen, so the trades-changed count is not used. This is research only; live trading is not changed.
