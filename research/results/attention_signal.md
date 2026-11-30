# Do sudden jumps in Wikipedia page views help the champion?

This study tests a simple rule: when a stock's Wikipedia page views suddenly jump, the champion skips new trades on that stock for the next 3 trading days, because a crowd rush often means a jumpy, news-driven stock. Trading with and without the rule from the 5 start dates, the result is keep (it helped) at 2x the usual views and drop (it did not help) at 3x the usual views.

A page-view spike is a day when a company's Wikipedia article got many more views than usual: the spike number is that day's views divided by the average of the previous 28 days, so 2 means twice the usual views and 3 means three times. A day's views only count from the next day, when they are published.

## Spike days since January 2024

| Ticker | Spike days at 2x | Spike days at 3x |
| --- | --- | --- |
| NVDA | 48 | 23 |
| AAPL | 17 | 6 |
| MSFT | 8 | 5 |
| SPY | 11 | 3 |
| QQQ | 6 | 0 |

## Threshold: 2x the usual views

**Verdict at 2x: keep.** The signal version won from 4 of 5 start dates, its average return is higher, and every run used real option prices.

The rule changed 20 trades in total across the 5 start dates.

| Start date | Return without | Return with | Trades without | Trades with | Trades changed | Real-priced with |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 44.4% | 45.2% | 116 | 115 | 3 | 94.8% |
| 2024-01-04 | 57.5% | 57.5% | 116 | 115 | 5 | 92.2% |
| 2024-01-09 | 32.3% | 33.8% | 117 | 116 | 3 | 92.2% |
| 2024-01-17 | 10.9% | 18.2% | 121 | 120 | 5 | 95.8% |
| 2024-01-24 | 19.3% | 20.8% | 113 | 111 | 4 | 96.4% |

## Threshold: 3x the usual views

**Verdict at 3x: drop.** The signal version won from 0 of 5 start dates (it needs at least 3 to be kept), so it is not helping.

The rule changed 0 trades in total across the 5 start dates.

| Start date | Return without | Return with | Trades without | Trades with | Trades changed | Real-priced with |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 40.8% | 40.8% | 116 | 116 | 0 | 94.8% |
| 2024-01-04 | 56.5% | 56.5% | 115 | 115 | 0 | 93.0% |
| 2024-01-09 | 30.1% | 30.1% | 115 | 115 | 0 | 93.0% |
| 2024-01-17 | 24.8% | 24.8% | 122 | 122 | 0 | 95.9% |
| 2024-01-24 | 17.6% | 17.6% | 113 | 113 | 0 | 95.6% |

## What this means

Trades already open are never closed early; only new trades are skipped. A rule is kept only if it wins from at least 3 of the 5 start dates, its average return is higher, and every run priced at least 90% of its trades from real option prices.
