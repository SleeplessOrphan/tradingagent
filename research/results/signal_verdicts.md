# Signal verdicts so far

So far 17 signals have been tested against the plain champion, and 4 of them were kept (4 more tests are waiting for data); 17 verdicts were measured against an older champion or one not recorded. Each one traded with and without the signal from 5 start dates, and it is only kept if it clearly helps using real option prices.

**What the verdicts mean:** keep = the signal helped and can be used; needs more data = not clear yet, so it waits for more or better prices; drop = the signal did not help and is set aside.

"Average change" is the signal's return minus the plain champion's return, averaged over the start dates, in percentage points (pp): -2.0 means 2 points lower, for example 10% instead of 12%. "Lowest real-priced share" is the smallest share of trades priced from real option prices in any of its runs; 90% or more is needed for a result to count as real.

| Signal | Verdict | Tested against | Start dates won | Average change (pp) | Lowest real-priced share | Report |
| --- | --- | --- | --- | --- | --- | --- |
| Attention neighbours 1.5x | keep | not recorded (older champion, worth re-running) | won from 5 of 5 start dates | +7.0 | 95.3% | [report](attention_neighbours_1.5x.md) |
| Attention neighbours 2.5x | keep | not recorded (older champion, worth re-running) | won from 4 of 5 start dates | +0.1 | 93.0% | [report](attention_neighbours_2.5x.md) |
| Earnings days v1 day before and day of | keep | not recorded (older champion, worth re-running) | won from 5 of 5 start dates | +2.4 | 95.1% | [report](earnings_days_v1_day_before_and_day_of.md) |
| Wikipedia views: 2x | keep | not recorded (older champion, worth re-running) | won from 4 of 5 start dates | +2.2 | 92.2% | [report](attention_signal_2x.md) |
| Breadth filter both | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -12.5 | 94.6% | [report](breadth_filter_both.md) |
| Breadth filter calls | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -16.3 | 94.7% | [report](breadth_filter_calls.md) |
| Breadth filter puts | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | 0.0 | 95.3% | [report](breadth_filter_puts.md) |
| Earnings days v2 three before one after | drop | not recorded (older champion, worth re-running) | won from 1 of 5 start dates | -6.4 | 94.8% | [report](earnings_days_v2_three_before_one_after.md) |
| Fed days: all three | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -11.8 | 93.0% | [report](fed_days_all_three.md) |
| Fed days: fed only | drop | not recorded (older champion, worth re-running) | won from 1 of 5 start dates | -7.5 | 93.2% | [report](fed_days_fed_only.md) |
| Fed days: inflation and jobs | drop | not recorded (older champion, worth re-running) | won from 1 of 5 start dates | -5.6 | 93.0% | [report](fed_days_inflation_and_jobs.md) |
| Jumpy pause: fast moves | drop | not recorded (older champion, worth re-running) | won from 1 of 5 start dates | -13.3 | 92.8% | [report](jumpy_switch_fast_moves.md) |
| Jumpy pause: not quiet | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -27.0 | 93.1% | [report](jumpy_switch_not_quiet.md) |
| Jumpy pause: slide | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -18.5 | 92.7% | [report](jumpy_switch_slide.md) |
| Policy signal chips | drop | not recorded (older champion, worth re-running) | won from 3 of 5 start dates | 0.0 | 95.4% | [report](policy_signal_chips.md) |
| Policy signal tariff | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -5.4 | 94.6% | [report](policy_signal_tariff.md) |
| Wikipedia views: 3x | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | 0.0 | 93.0% | [report](attention_signal_3x.md) |

## Waiting for data

These ideas have not been tested yet because the data they need is missing.

| Test | Why it is waiting | Report |
| --- | --- | --- |
| README | The loader must run first: `python -m research.insider_buys`. | [open it](README.md) |
| Insider buying | The loader must run first: `python -m research.insider_buys`. | [open it](insider_signal.md) |
| Congress trades | The loader must run first: `python -m research.politician_trades`. | [open it](politician_signal.md) |
| Politician trades | Could not reach: House, Senate. | [open it](politician_trades.md) |
