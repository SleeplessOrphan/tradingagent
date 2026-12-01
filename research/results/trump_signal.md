# Do Trump's posts about tariffs and chips help the champion?

The best rule so far was the busy-day rule, with the verdict keep. Each rule is tried with and without it from the 5 start dates, using only posts we could already have acted on.

## Posts in each test period

Posts whose usable day falls on or after each start date. The busy-day column counts posts made on days with 3 or more posts.

| Start date | Tariff posts | Chips posts | Busy-day posts |
| --- | --- | --- | --- |
| 2024-01-02 | 422 | 47 | 344 |
| 2024-01-04 | 421 | 47 | 344 |
| 2024-01-09 | 421 | 47 | 344 |
| 2024-01-17 | 421 | 47 | 344 |
| 2024-01-24 | 421 | 47 | 344 |

## The tariff rule

When Trump posts about tariffs, the champion skips new trades on every stock on the usable day of the post and on the next trading day.

Posts of this kind in the table: 422. The rule changed 457 trades in total.

**Verdict for the tariff rule: drop.** The signal version won from 2 of 5 start dates, but its average return is lower than the plain champion's.

| Start date | Return without | Return with | Trades without | Trades with | Trades changed | Real-priced with |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 103.8% | 114.5% | 123 | 95 | 104 | 93.7% |
| 2024-01-04 | 125.2% | 116.2% | 116 | 94 | 86 | 93.6% |
| 2024-01-09 | 70.7% | 71.3% | 122 | 98 | 90 | 93.9% |
| 2024-01-17 | 71.0% | 58.3% | 112 | 92 | 86 | 98.9% |
| 2024-01-24 | 62.3% | 51.9% | 117 | 96 | 91 | 97.9% |

| Planned start date | First trading day | Better with the rule? |
| --- | --- | --- |
| 2024-01-02 | 2024-01-02 | yes |
| 2024-01-04 | 2024-01-04 | no |
| 2024-01-09 | 2024-01-09 | yes |
| 2024-01-17 | 2024-01-17 | no |
| 2024-01-24 | 2024-01-24 | no |

## The chips rule

When Trump posts about chips, the champion skips new trades on the chip makers (NVDA, AMD, AVGO, INTC, MU, QCOM, TSM, SMH) on the usable day of the post and on the next trading day.

Posts of this kind in the table: 47. The rule changed 50 trades in total.

**Verdict for the chips rule: drop.** The signal version won from 0 of 5 start dates (it needs at least 3 to be kept), so it is not helping.

| Start date | Return without | Return with | Trades without | Trades with | Trades changed | Real-priced with |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 103.8% | 99.6% | 123 | 121 | 10 | 94.2% |
| 2024-01-04 | 128.6% | 125.4% | 116 | 114 | 10 | 94.7% |
| 2024-01-09 | 67.2% | 64.3% | 123 | 121 | 10 | 95.0% |
| 2024-01-17 | 71.0% | 67.0% | 112 | 110 | 10 | 99.1% |
| 2024-01-24 | 62.1% | 59.5% | 116 | 114 | 10 | 97.4% |

| Planned start date | First trading day | Better with the rule? |
| --- | --- | --- |
| 2024-01-02 | 2024-01-02 | no |
| 2024-01-04 | 2024-01-04 | no |
| 2024-01-09 | 2024-01-09 | no |
| 2024-01-17 | 2024-01-17 | no |
| 2024-01-24 | 2024-01-24 | no |

## The busy-day rule

On a day with 3 or more posts on our topics (tariffs, chips or the market), the champion skips all new trades on every stock, that day only.

Posts on busy days in the table: 344. The rule changed 220 trades in total.

**Verdict for the busy-day rule: keep.** The signal version won from 3 of 5 start dates, its average return is higher, and every run used real option prices.

| Start date | Return without | Return with | Trades without | Trades with | Trades changed | Real-priced with |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 101.1% | 101.2% | 123 | 120 | 41 | 94.2% |
| 2024-01-04 | 125.1% | 123.5% | 116 | 113 | 45 | 93.8% |
| 2024-01-09 | 67.2% | 75.5% | 123 | 118 | 45 | 94.9% |
| 2024-01-17 | 71.0% | 72.4% | 112 | 109 | 45 | 99.1% |
| 2024-01-24 | 62.1% | 54.3% | 116 | 114 | 44 | 97.4% |

| Planned start date | First trading day | Better with the rule? |
| --- | --- | --- |
| 2024-01-02 | 2024-01-02 | yes |
| 2024-01-04 | 2024-01-04 | no |
| 2024-01-09 | 2024-01-09 | yes |
| 2024-01-17 | 2024-01-17 | yes |
| 2024-01-24 | 2024-01-24 | no |

## What this means

A post counts from its usable day: a post made after 3:30 pm New York time, or on a weekend, counts from the next trading day, never the same day. Trades already open are never closed early. A rule is kept only if it wins from at least 3 of the 5 start dates, its average return is higher, and every run priced at least 90% of its trades from real option prices.
