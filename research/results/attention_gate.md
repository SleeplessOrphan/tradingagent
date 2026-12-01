# The Wikipedia page-view rule through the official promotion check

The page-view rule failed the official promotion check, passing from only 3 of 5 start dates. It would need to pass from at least 3 of 5 to be worth promoting.

Nothing was promoted: the champion is unchanged, and whether to promote is Kirsten's decision. The candidate file is saved next to this report as `attention_gate_candidate.py` so it can be read.

The check replays the champion and the candidate (the champion that skips new trades for 3 trading days after a stock's Wikipedia page views reach 2 times the usual) from 5 start dates, using real option prices. At least 90% of trades must be real-priced, and the candidate must win from 3 of 5 start dates and hold up over the last 6 months.

| Start date | Champion return | Candidate return | Champion worst dip | Candidate worst dip | Champion real-priced | Candidate real-priced | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 72.2% | 77.5% | 23.6% | 21.4% | 94.9% | 94.7% | passed |
| 2024-01-04 | 79.4% | 82.0% | 22.6% | 20.6% | 95.1% | 94.9% | passed |
| 2024-01-09 | 39.4% | 44.1% | 23.4% | 21.9% | 95.8% | 95.7% | passed |
| 2024-01-17 | 54.8% | 54.7% | 20.6% | 19.7% | 98.5% | 98.5% | failed: it did not beat the champion by enough |
| 2024-01-24 | 17.5% | 14.3% | 22.8% | 21.7% | 96.2% | 96.2% | failed: it did not beat the champion by enough; in one test period it did much worse than the champion |
