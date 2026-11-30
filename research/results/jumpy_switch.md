# Does pausing new trades when the market turns jumpy help?

Of the three warnings, pausing on "fast moves" did best, and its verdict is drop. It changed the champion's average return by -13.3 percentage points compared with never pausing.

## Switch rules

Each switch looks only at S&P closes up to that evening, so it never uses prices from the future.

### fast moves

- **Measure:** how big the S&P's (SPY) daily moves were over the last 20 trading days, worked out as a yearly figure.
- **Threshold:** above 15% a year (the same line that labels a quarter jumpy).
- **When it trips:** the champion skips all new trades the next morning, calls and puts alike.
- **When it switches back:** once the moves calm down to 15% or less. New trades start again on the first evening the warning is off; trades already open always run as usual.

### slide

- **Measure:** how far the S&P (SPY) closed below its highest close of the last 60 trading days.
- **Threshold:** more than 5% below that high.
- **When it trips:** the champion skips all new trades the next morning, calls and puts alike.
- **When it switches back:** once the S&P is back within 5% of its 60-day high. New trades start again on the first evening the warning is off; trades already open always run as usual.

### not quiet

- **Measure:** the agreed quiet-day test on the S&P (SPY): it closed above its 50-day average, higher than 20 trading days ago, and its daily moves over the last 20 days work out below 15% a year.
- **Threshold:** any one of those three fails (for example moves of 15% a year or more).
- **When it trips:** the champion skips all new trades the next morning, calls and puts alike.
- **When it switches back:** once all three pass again (a quiet day). New trades start again on the first evening the warning is off; trades already open always run as usual.

## fast moves: verdict drop

The signal version won from 1 of 5 start dates (it needs at least 3 to be kept), so it is not helping.

| Start date | Return without | Return with | Worst dip without | Worst dip with | Trades changed | Real-priced with |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 44.4% | 49.8% | -18.2% | -20.2% | 37 | 96.3% |
| 2024-01-04 | 43.7% | 38.4% | -18.3% | -17.1% | 37 | 94.1% |
| 2024-01-09 | 31.5% | 5.3% | -18.7% | -19.9% | 42 | 95.1% |
| 2024-01-17 | 23.2% | 0.3% | -21.1% | -19.6% | 42 | 98.2% |
| 2024-01-24 | 20.4% | 3.1% | -16.9% | -16.5% | 54 | 98.0% |

## slide: verdict drop

The signal version won from 0 of 5 start dates (it needs at least 3 to be kept), so it is not helping.

| Start date | Return without | Return with | Worst dip without | Worst dip with | Trades changed | Real-priced with |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 55.9% | 42.4% | -19.3% | -17.7% | 21 | 94.6% |
| 2024-01-04 | 51.5% | 37.1% | -19.1% | -15.9% | 22 | 92.8% |
| 2024-01-09 | 27.0% | 7.3% | -19.1% | -21.2% | 15 | 92.7% |
| 2024-01-17 | 28.0% | 6.0% | -19.6% | -18.8% | 22 | 95.6% |
| 2024-01-24 | 17.7% | -5.1% | -17.0% | -15.7% | 14 | 95.1% |

## not quiet: verdict drop

The signal version won from 0 of 5 start dates (it needs at least 3 to be kept), so it is not helping.

| Start date | Return without | Return with | Worst dip without | Worst dip with | Trades changed | Real-priced with |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 44.5% | 26.0% | -18.0% | -19.9% | 65 | 94.3% |
| 2024-01-04 | 42.2% | 20.9% | -20.5% | -19.3% | 67 | 94.3% |
| 2024-01-09 | 30.1% | -4.6% | -19.3% | -19.8% | 69 | 94.4% |
| 2024-01-17 | 23.7% | -9.0% | -21.1% | -18.0% | 72 | 98.9% |
| 2024-01-24 | 17.0% | -10.8% | -17.6% | -16.8% | 83 | 98.8% |

A switch is kept only if it wins from at least 3 of the 5 start dates, its average return is higher, and every run priced at least 90% of its trades from real option prices. This is research only; live trading is not changed.
