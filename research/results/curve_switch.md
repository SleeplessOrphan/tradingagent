# Switch to cash when the champion's own results turn bad

We tested stepping into cash whenever the champion's own recent results turn bad, and back in once they recover. Verdicts: 10 days / -3%: drop; 10 days / -5%: keep; 20 days / -3%: drop; 20 days / -5%: drop.

This is a replay of saved money curves (a quick check, not a full backtest); a keeper needs a full real-price backtest next.

## Last 10 days, -3%: drop

- **What is measured:** the champion's own result over the last 10 trading days.
- **Threshold:** below -3%.
- **What happens when it trips:** the next day onwards the money sits in cash.
- **When it switches back:** the day after the champion's own result (still tracked as if it had traded) climbs back above 0%.

Verdict: **drop** (keep = beats the plain champion from at least 3 of 5 start dates with a higher average; drop = wins from 1 or fewer or a lower average).

| Start | Switched | Champion | Switched worst dip | Champion worst dip | Switches | Days in cash |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 70.2% | 82.0% | -17.1% | -16.6% | 24 | 17.0% |
| 2024-01-04 | 70.2% | 82.0% | -17.1% | -16.6% | 24 | 17.0% |
| 2024-01-09 | 68.6% | 80.4% | -17.1% | -16.6% | 24 | 17.1% |
| 2024-01-17 | 71.4% | 83.3% | -17.1% | -16.6% | 24 | 17.2% |
| 2024-01-24 | 61.2% | 71.7% | -17.1% | -16.6% | 24 | 17.0% |

## Last 10 days, -5%: keep

- **What is measured:** the champion's own result over the last 10 trading days.
- **Threshold:** below -5%.
- **What happens when it trips:** the next day onwards the money sits in cash.
- **When it switches back:** the day after the champion's own result (still tracked as if it had traded) climbs back above 0%.

Verdict: **keep** (keep = beats the plain champion from at least 3 of 5 start dates with a higher average; drop = wins from 1 or fewer or a lower average).

| Start | Switched | Champion | Switched worst dip | Champion worst dip | Switches | Days in cash |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 83.7% | 82.0% | -15.3% | -16.6% | 8 | 7.7% |
| 2024-01-04 | 83.7% | 82.0% | -15.3% | -16.6% | 8 | 7.7% |
| 2024-01-09 | 82.1% | 80.4% | -15.3% | -16.6% | 8 | 7.7% |
| 2024-01-17 | 85.0% | 83.3% | -15.3% | -16.6% | 8 | 7.8% |
| 2024-01-24 | 73.3% | 71.7% | -15.3% | -16.6% | 8 | 7.8% |

## Last 20 days, -3%: drop

- **What is measured:** the champion's own result over the last 20 trading days.
- **Threshold:** below -3%.
- **What happens when it trips:** the next day onwards the money sits in cash.
- **When it switches back:** the day after the champion's own result (still tracked as if it had traded) climbs back above 0%.

Verdict: **drop** (keep = beats the plain champion from at least 3 of 5 start dates with a higher average; drop = wins from 1 or fewer or a lower average).

| Start | Switched | Champion | Switched worst dip | Champion worst dip | Switches | Days in cash |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 62.9% | 82.0% | -20.2% | -16.6% | 26 | 21.1% |
| 2024-01-04 | 62.9% | 82.0% | -20.2% | -16.6% | 26 | 21.1% |
| 2024-01-09 | 61.4% | 80.4% | -20.2% | -16.6% | 26 | 21.2% |
| 2024-01-17 | 64.0% | 83.3% | -20.2% | -16.6% | 26 | 21.4% |
| 2024-01-24 | 53.1% | 71.7% | -20.2% | -16.6% | 26 | 21.1% |

## Last 20 days, -5%: drop

- **What is measured:** the champion's own result over the last 20 trading days.
- **Threshold:** below -5%.
- **What happens when it trips:** the next day onwards the money sits in cash.
- **When it switches back:** the day after the champion's own result (still tracked as if it had traded) climbs back above 0%.

Verdict: **drop** (keep = beats the plain champion from at least 3 of 5 start dates with a higher average; drop = wins from 1 or fewer or a lower average).

| Start | Switched | Champion | Switched worst dip | Champion worst dip | Switches | Days in cash |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-01-02 | 66.6% | 82.0% | -17.7% | -16.6% | 10 | 7.4% |
| 2024-01-04 | 66.6% | 82.0% | -17.7% | -16.6% | 10 | 7.4% |
| 2024-01-09 | 65.1% | 80.4% | -17.7% | -16.6% | 10 | 7.4% |
| 2024-01-17 | 67.8% | 83.3% | -17.7% | -16.6% | 10 | 7.5% |
| 2024-01-24 | 56.6% | 71.7% | -17.7% | -16.6% | 10 | 7.1% |
