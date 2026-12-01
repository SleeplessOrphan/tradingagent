# Signal verdicts so far

So far 20 signals have been tested against the plain champion, and 5 of them were kept (4 more tests are waiting for data); 2 of the 5 kept signals also passed the harder check; 17 verdicts were measured against an older champion or one not recorded. Each one traded with and without the signal from 5 start dates, and it is only kept if it clearly helps using real option prices.

**What the verdicts mean:** keep = the signal helped and can be used; needs more data = not clear yet, so it waits for more or better prices; drop = the signal did not help and is set aside.

"Average change" is the signal's return minus the plain champion's return, averaged over the start dates, in percentage points (pp): -2.0 means 2 points lower, for example 10% instead of 12%. "Lowest real-priced share" is the smallest share of trades priced from real option prices in any of its runs; 90% or more is needed for a result to count as real.

The harder check re-runs a kept signal from 21 start days and over the last 6 months, to see whether it still helps when the start date and the most recent months change.

| Signal | Verdict | Tested against | Start dates won | Average change (pp) | Lowest real-priced share | Harder check | Report |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Attention neighbours 1.5x | keep | not recorded (older champion, worth re-running) | won from 5 of 5 start dates | +7.0 | 95.3% | drop: won 9 of 21, last 6 months held | [report](attention_neighbours_1.5x.md) |
| Attention neighbours 2.5x | keep | not recorded (older champion, worth re-running) | won from 4 of 5 start dates | +0.1 | 93.0% | not run yet | [report](attention_neighbours_2.5x.md) |
| Earnings days v1 day before and day of | keep | not recorded (older champion, worth re-running) | won from 5 of 5 start dates | +2.4 | 95.1% | still keep: won 19 of 21, last 6 months held | [report](earnings_days_v1_day_before_and_day_of.md) |
| Europe signal call | keep | v15 | won from 4 of 5 start dates | +1.8 | 94.8% | not run yet | [report](europe_signal_call.md) |
| Wikipedia views: 2x | keep | not recorded (older champion, worth re-running) | won from 4 of 5 start dates | +2.2 | 92.2% | still keep: won 20 of 21, last 6 months held | [report](attention_signal_2x.md) |
| Breadth filter both | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -12.5 | 94.6% | not run yet | [report](breadth_filter_both.md) |
| Breadth filter calls | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -16.3 | 94.7% | not run yet | [report](breadth_filter_calls.md) |
| Breadth filter puts | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | 0.0 | 95.3% | not run yet | [report](breadth_filter_puts.md) |
| Earnings days v2 three before one after | drop | not recorded (older champion, worth re-running) | won from 1 of 5 start dates | -6.4 | 94.8% | not run yet | [report](earnings_days_v2_three_before_one_after.md) |
| Europe signal put | drop | v15 | won from 0 of 5 start dates | 0.0 | 94.9% | not run yet | [report](europe_signal_put.md) |
| Fed days: all three | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -11.8 | 93.0% | not run yet | [report](fed_days_all_three.md) |
| Fed days: fed only | drop | not recorded (older champion, worth re-running) | won from 1 of 5 start dates | -7.5 | 93.2% | not run yet | [report](fed_days_fed_only.md) |
| Fed days: inflation and jobs | drop | not recorded (older champion, worth re-running) | won from 1 of 5 start dates | -5.6 | 93.0% | not run yet | [report](fed_days_inflation_and_jobs.md) |
| Jumpy pause: fast moves | drop | not recorded (older champion, worth re-running) | won from 1 of 5 start dates | -13.3 | 92.8% | not run yet | [report](jumpy_switch_fast_moves.md) |
| Jumpy pause: not quiet | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -27.0 | 93.1% | not run yet | [report](jumpy_switch_not_quiet.md) |
| Jumpy pause: slide | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -18.5 | 92.7% | not run yet | [report](jumpy_switch_slide.md) |
| Policy signal chips | drop | not recorded (older champion, worth re-running) | won from 3 of 5 start dates | 0.0 | 95.4% | still keep: won 13 of 21, last 6 months held | [report](policy_signal_chips.md) |
| Policy signal tariff | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | -5.4 | 94.6% | not run yet | [report](policy_signal_tariff.md) |
| Stacked signals | drop | v15 | won from 1 of 5 start dates | -4.3 | 94.5% | not run yet | [report](stacked_signals.md) |
| Wikipedia views: 3x | drop | not recorded (older champion, worth re-running) | won from 0 of 5 start dates | 0.0 | 93.0% | not run yet | [report](attention_signal_3x.md) |

## Waiting for data

These ideas have not been tested yet because the data they need is missing.

| Test | Why it is waiting | Report |
| --- | --- | --- |
| README | The loader must run first: `python -m research.insider_buys`. | [open it](README.md) |
| Insider buying | The loader must run first: `python -m research.insider_buys`. | [open it](insider_signal.md) |
| Congress trades | The loader must run first: `python -m research.politician_trades`. | [open it](politician_signal.md) |
| Politician trades | ## Downloads - House: https://house-stock-watcher-data.s3-us-west-2.amazonaws.com/data/all_transactions.json: failed: refused (the site would not let us in) - House: https://raw.githubusercontent.com/timothycarambat/house-stock-watcher-data/master/data/all_transactions.json: failed: not found - Senate: https://senate-stock-watcher-data.s3-us-west-2.amazonaws.com/aggregate/all_transactions.json: failed: refused (the site would not let us in) - Senate: https://raw.githubusercontent.com/timothycarambat/senate-stock-watcher-data/master/aggregate/all_transactions.json: failed: no usable trades in it Could not reach: House, Senate. | [open it](politician_trades.md) |
