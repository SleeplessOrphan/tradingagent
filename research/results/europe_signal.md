# Europe opening gap test

The best variant was to skip new calls on big-up days, and its verdict is keep. The other variant was tested the same way and is reported below.

The opening gap is how far a market's first price of the day sits above or below its price at yesterday's close, and Europe's is known hours before the US market opens.

Since January 2024 there were 82 big-up days (a gap in the top 10% of the 250 days before it).
Since January 2024 there were 73 big-down days (a gap in the bottom 10% of the 250 days before it).

## Skip new calls on big-up days

- What is measured: the Europe opening gap of the day (average of the UK, Euro Stoxx 50 and DAX indexes), compared with the gaps of the 250 trading days before it.
- Threshold: a day is big-up when its gap is in the top 10%.
- When it trips: the champion does not open new calls that day; trades already open run as usual.

Verdict: keep. The signal version won from 4 of 5 start dates, its average return is higher, and every run used real option prices.

| Start date | Return without | Return with | S&P 500 | Trades without | Trades with | Trades changed |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 95.3% | 100.4% | 61.4% | 118 | 116 | 42 |
| 2024-01-04 | 102.8% | 105.6% | 63.3% | 117 | 117 | 50 |
| 2024-01-09 | 62.9% | 63.1% | 61.0% | 121 | 116 | 47 |
| 2024-01-17 | 56.7% | 56.5% | 61.5% | 111 | 109 | 44 |
| 2024-01-24 | 49.3% | 50.8% | 57.2% | 115 | 111 | 48 |

## Skip new puts on big-down days

- What is measured: the Europe opening gap of the day (average of the UK, Euro Stoxx 50 and DAX indexes), compared with the gaps of the 250 trading days before it.
- Threshold: a day is big-down when its gap is in the bottom 10%.
- When it trips: the champion does not open new puts that day; trades already open run as usual.

Verdict: drop. The signal version won from 0 of 5 start dates (it needs at least 3 to be kept), so it is not helping.

| Start date | Return without | Return with | S&P 500 | Trades without | Trades with | Trades changed |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 95.3% | 95.3% | 61.2% | 118 | 118 | 0 |
| 2024-01-04 | 100.4% | 100.4% | 63.1% | 117 | 117 | 0 |
| 2024-01-09 | 57.6% | 57.6% | 60.8% | 121 | 121 | 0 |
| 2024-01-17 | 55.2% | 55.2% | 61.3% | 114 | 114 | 0 |
| 2024-01-24 | 53.9% | 53.9% | 57.0% | 116 | 116 | 0 |
