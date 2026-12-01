# Scoreboard: every version against the S&P 500

From the 5 start dates, v15 is closest to doubling the S&P 500: it made 85.5% on average against the S&P's 61.0%, which is 1.40 times as much. In the wide study (planned for 21 start days, 21 in this file), v11 did best: it made 0.57 times the S&P's return, which is 1.43 short of the 2.00 target.

| Version | Avg return | S&P return | Ratio | Gap to 2x | Worst dip | Real trades | Label | Start 1 | Start 2 | Start 3 | Start 4 | Start 5 | Beat champion |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 13.7% | 58.6% | 0.23x | +1.77 | -22.8% | 0.0% | estimated | 10.5% | 13.5% | 22.4% | 23.9% | -1.9% | beat the champion from 0 of 5 start dates |
| v3 | 14.0% | 58.6% | 0.24x | +1.76 | -6.6% | 0.0% | estimated | 16.5% | 14.3% | 12.6% | 14.4% | 12.0% | beat the champion from 0 of 5 start dates |
| v4 | 13.7% | 58.6% | 0.23x | +1.77 | -22.8% | 0.0% | estimated | 10.5% | 13.5% | 22.4% | 23.9% | -1.9% | beat the champion from 0 of 5 start dates |
| v5 | 48.6% | 58.6% | 0.83x | +1.17 | -20.3% | 0.0% | estimated | 45.6% | 44.7% | 62.0% | 67.1% | 23.8% | beat the champion from 0 of 5 start dates |
| v6 | 73.4% | 58.6% | 1.25x | +0.75 | -14.7% | 0.0% | estimated | 68.9% | 77.7% | 81.1% | 97.4% | 41.9% | beat the champion from 2 of 5 start dates |
| v7 | 23.8% | 58.6% | 0.41x | +1.59 | -14.1% | 64.1% | estimated | 28.5% | 40.2% | 18.5% | 16.5% | 15.5% | beat the champion from 0 of 5 start dates |
| v8 | 21.0% | 58.6% | 0.36x | +1.64 | -20.9% | 94.1% | real | 38.9% | 46.9% | 12.6% | 6.0% | 0.5% | beat the champion from 0 of 5 start dates |
| v9 | 21.6% | 58.6% | 0.37x | +1.63 | -23.8% | 93.9% | real | 46.4% | 46.2% | 14.7% | 0.6% | 0.3% | beat the champion from 0 of 5 start dates |
| v10 | 35.8% | 58.6% | 0.61x | +1.39 | -20.6% | 95.4% | real | 56.8% | 71.8% | 21.2% | 11.6% | 17.6% | beat the champion from 0 of 5 start dates |
| v11 | 28.9% | 58.6% | 0.49x | +1.51 | -24.0% | 93.6% | real | 51.2% | 52.9% | 20.8% | 11.7% | 7.9% | beat the champion from 0 of 5 start dates |
| v12 | 26.7% | 61.0% | 0.44x | +1.56 | -19.8% | 95.3% | real | 42.2% | 39.3% | 18.9% | 13.6% | 19.6% | beat the champion from 0 of 5 start dates |
| v13 | 32.1% | 61.0% | 0.53x | +1.47 | -26.6% | 96.6% | real | 51.3% | 41.2% | 24.5% | 34.5% | 9.0% | beat the champion from 0 of 5 start dates |
| v14 | 33.4% | 61.0% | 0.55x | +1.45 | -25.7% | 97.0% | real | 50.7% | 43.0% | 29.0% | 34.5% | 9.8% | beat the champion from 0 of 5 start dates |
| v15 (champion) | 85.5% | 61.0% | 1.40x | +0.60 | -22.1% | 96.5% | real | 107.9% | 123.6% | 66.9% | 67.3% | 62.0% | beat the champion from 0 of 5 start dates |

## From every start day (28 Dec 2023 to 29 Jan 2024)

| Version | Start days counted | Avg return | Median return | Worst start day | Best start day | Ratio to the market | Beat the champion |
|---|---|---|---|---|---|---|---|
| v9 | 21 of 21 start days | 26.2% | 24.4% | 4.2% | 60.8% | 0.46x | n/a |
| v10 | 21 of 21 start days | 30.3% | 26.2% | 3.6% | 58.6% | 0.53x | n/a |
| v11 | 21 of 21 start days | 32.8% | 28.3% | 8.0% | 63.1% | 0.57x | n/a |
| S&P 500 (buy and hold) | 21 start days | 57.5% | 57.9% | 53.1% | 61.0% | 1.00x | n/a |

A start day is left out of a version's numbers if it failed or fewer than 90% of its trades were priced from real option prices. The ratio compares the averages over the same days.

## What the columns mean

- **Avg return**: how much money the version made, on average, across the start dates.
- **S&P return**: what the S&P 500 did over those very same days.
- **Ratio**: our return divided by the S&P's. 2.00x means we doubled the S&P, which is the goal.
- **Gap to 2x**: how far the ratio is from 2. A plus sign means still short, a minus sign means past the goal.
- **Worst dip**: the biggest fall from a high point that the version suffered on any start date.
- **Real trades**: the share of trades priced from real option prices, on average.
- **Label**: "real" means 90% or more of trades were real-priced on every start date; otherwise "estimated", which does not count as proof.
- **Start 1 to 5**: the return from each of the five January 2024 start dates.
- **Beat champion**: on how many start dates the version did better than the version trading live (ties do not count).
