# Does skipping the riskiest trades on weak or strong breadth help?

The best rule was "skip new puts when breadth is above 70%", and its verdict is drop. It averaged 31.3% across the 5 start dates.

Breadth is simply the share of big stocks trading above their average price of the last 50 days, so high means a broad rally and low means a weak market. Each rule looks only at that evening's breadth, and trades already open run as usual.

## Skip new calls when breadth is below 40%: verdict drop

- **Measure:** breadth, the share of big stocks above their 50-day average price, at the evening's close.
- **Threshold:** below 40%.
- **When it trips:** the champion skips new calls the next morning; puts go ahead.

The signal version won from 0 of 5 start dates (it needs at least 3 to be kept), so it is not helping.

| Start date | Return without | Return with | Worst dip without | Worst dip with | Trades changed |
| --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 50.4% | 33.8% | -24.3% | -21.6% | 29 |
| 2024-01-04 | 54.2% | 36.9% | -23.8% | -20.7% | 37 |
| 2024-01-09 | 14.3% | -2.6% | -24.3% | -24.4% | 30 |
| 2024-01-17 | 37.7% | 16.1% | -21.0% | -19.2% | 30 |
| 2024-01-24 | 7.5% | -1.4% | -23.7% | -20.8% | 30 |

## Skip new puts when breadth is above 70%: verdict drop

- **Measure:** breadth, the share of big stocks above their 50-day average price, at the evening's close.
- **Threshold:** above 70%.
- **When it trips:** the champion skips new puts the next morning; calls go ahead.

The signal version won from 0 of 5 start dates (it needs at least 3 to be kept), so it is not helping.

| Start date | Return without | Return with | Worst dip without | Worst dip with | Trades changed |
| --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 57.5% | 57.5% | -24.0% | -24.0% | 0 |
| 2024-01-04 | 37.3% | 37.3% | -24.6% | -24.6% | 0 |
| 2024-01-09 | 12.0% | 12.0% | -24.3% | -24.3% | 0 |
| 2024-01-17 | 38.4% | 38.4% | -20.4% | -20.4% | 0 |
| 2024-01-24 | 11.4% | 11.4% | -23.7% | -23.7% | 0 |

## Skip new calls below 40% and new puts above 70%: verdict drop

- **Measure:** breadth, the share of big stocks above their 50-day average price, at the evening's close.
- **Threshold:** below 40% for calls, above 70% for puts.
- **When it trips:** the champion skips new calls on weak breadth and new puts on strong breadth.

The signal version won from 0 of 5 start dates (it needs at least 3 to be kept), so it is not helping.

| Start date | Return without | Return with | Worst dip without | Worst dip with | Trades changed |
| --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 60.3% | 47.8% | -24.5% | -22.1% | 30 |
| 2024-01-04 | 38.6% | 32.0% | -23.6% | -22.2% | 31 |
| 2024-01-09 | 11.3% | 3.8% | -25.0% | -24.2% | 31 |
| 2024-01-17 | 40.0% | 17.8% | -20.7% | -18.7% | 34 |
| 2024-01-24 | 5.5% | -8.2% | -23.0% | -20.4% | 36 |

A rule is kept only if it wins from at least 3 of the 5 start dates, its average is higher, and every run priced at least 90% of its trades from real option prices. Research only; live trading is unchanged.
