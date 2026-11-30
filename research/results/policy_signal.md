# Do tariff and chip export announcements help the champion?

The best rule was the chips rule, with the verdict keep. Each rule was tried with and without it from the 5 start dates, using only announcements already printed in the Federal Register.

## The tariff rule

When a tariff announcement is published, the champion skips new trades on every stock for 2 trading days (the publication day and the day after).

Announcements of this kind in the table: 10445. The rule changed 619 trades in total.

**Verdict for the tariff rule: drop.** The signal version won from 0 of 5 start dates (it needs at least 3 to be kept), so it is not helping.

| Start date | Return without | Return with | Trades without | Trades with | Trades changed | Real-priced with |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 62.0% | -0.3% | 122 | 5 | 125 | 100.0% |
| 2024-01-04 | 66.2% | -1.6% | 120 | 5 | 123 | 100.0% |
| 2024-01-09 | 22.7% | -1.6% | 123 | 5 | 126 | 100.0% |
| 2024-01-17 | 34.3% | -1.0% | 120 | 6 | 124 | 100.0% |
| 2024-01-24 | 20.3% | -0.3% | 118 | 5 | 121 | 100.0% |

| Planned start date | First trading day | Better with the rule? |
| --- | --- | --- |
| 2024-01-02 | 2024-01-02 | no |
| 2024-01-04 | 2024-01-04 | no |
| 2024-01-09 | 2024-01-09 | no |
| 2024-01-17 | 2024-01-17 | no |
| 2024-01-24 | 2024-01-24 | no |

## The chips rule

When a chip export announcement is published, the champion skips new trades on the chip makers (NVDA, AMD, AVGO, INTC, MU, QCOM, TSM, SMH) for 2 trading days (the publication day and the day after).

Announcements of this kind in the table: 256. The rule changed 12 trades in total.

**Verdict for the chips rule: keep.** The signal version won from 4 of 5 start dates, its average return is higher, and every run used real option prices.

| Start date | Return without | Return with | Trades without | Trades with | Trades changed | Real-priced with |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 47.3% | 49.4% | 116 | 115 | 1 | 94.8% |
| 2024-01-04 | 56.6% | 58.1% | 116 | 115 | 1 | 93.0% |
| 2024-01-09 | 32.8% | 33.2% | 114 | 114 | 2 | 93.0% |
| 2024-01-17 | 12.2% | 10.3% | 121 | 120 | 5 | 95.8% |
| 2024-01-24 | 26.4% | 28.0% | 111 | 110 | 3 | 95.5% |

| Planned start date | First trading day | Better with the rule? |
| --- | --- | --- |
| 2024-01-02 | 2024-01-02 | yes |
| 2024-01-04 | 2024-01-04 | yes |
| 2024-01-09 | 2024-01-09 | yes |
| 2024-01-17 | 2024-01-17 | no |
| 2024-01-24 | 2024-01-24 | yes |

## What this means

An announcement counts from the day it was published, never from the earlier signing day. Trades already open are never closed early. A rule is kept only if it wins from at least 3 of the 5 start dates, its average return is higher, and every run priced at least 90% of its trades from real option prices.
