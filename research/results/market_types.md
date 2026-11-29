# Smooth, flat and jumpy quarters since 2024

Since January 2024 there have been 12 quarters: 4 smooth, 3 flat and 5 jumpy, each labelled by how the S&P 500 behaved. The tables below show how each technique already tried on real option prices did in each kind of quarter.

## Part 1: the quarters

- **Jumpy:** the S&P's daily moves add up to 15% a year or more, or it fell 8% or more from a high inside the quarter.
- **Flat:** not jumpy, and the S&P ended the quarter less than 3% up or down.
- **Smooth:** not jumpy, and the S&P moved more than that, a steady climb or slide.

| Quarter | Label | S&P move | Jumpiness (yearly volatility) | Biggest fall from a high |
| --- | --- | --- | --- | --- |
| 2024Q1 | smooth | +11.0% | 10.9% | -1.7% |
| 2024Q2 | smooth | +4.3% | 10.5% | -5.3% |
| 2024Q3 | jumpy | +5.8% | 15.6% | -8.4% |
| 2024Q4 | flat | +2.4% | 13.0% | -3.6% |
| 2025Q1 | jumpy | -4.3% | 16.1% | -10.0% |
| 2025Q2 | jumpy | +10.8% | 30.1% | -12.0% |
| 2025Q3 | smooth | +8.1% | 8.6% | -2.4% |
| 2025Q4 | flat | +2.7% | 12.5% | -5.1% |
| 2026Q1 | jumpy | -4.4% | 14.2% | -8.9% |
| 2026Q2 | smooth | +15.1% | 13.7% | -4.5% |
| 2026Q3 | flat | +2.4% | 10.9% | -3.4% |
| 2026Q4 (part-finished) | jumpy | -4.4% | 23.2% | -11.3% |

A quarter marked part-finished is still running, so its label and money are so far only. Each quarter is measured from the last close before it; 2024 Q1 has no earlier close in the record, so it is measured from its first close.

## Part 2: how each technique did in each kind

2 estimated line(s) were left out; only lines priced from real option prices are shown.

### Smooth quarters

| Version | Name | Quarters won | Total gain or loss |
| --- | --- | --- | --- |
| v11 | v11: the version trading now | 2 of 4 | +$25,861 |
| v9 | v9: v8 with 2.3% per trade (was 2%) | 3 of 4 | +$35,932 |
| risk3 | v7 with 3% per trade (no brake) | 3 of 4 | +$32,085 |
| risk5 | v7 with 5% per trade, the contest maximum (no brake) | 2 of 4 | +$34,334 |
| trend_cut60 | Breadth rule: short holds only when over 60% of stocks are above their 50-day average | 4 of 4 | +$71,946 |
| earn_075 | Current version + earnings lottery tickets (0.75% each) | 3 of 4 | +$36,680 |
| index_qqq_70 | Plus a QQQ call (2%) only in very broad calm rallies (breadth over 70%, VIX under 18) | 3 of 4 | +$34,488 |
| fix_streak_qqq70 | Pause 5 days after 2 stops in a row + QQQ call in very broad calm rallies | 3 of 4 | +$34,098 |
| form_switch | Switch to S&P calls when the champion lost money over 3 months and the S&P is rising (2 month-ends in a row) | 3 of 4 | +$17,939 |
| form_switch_half | Half-switch: as above, but the champion keeps trading at half size | 3 of 4 | +$25,031 |
| form_switch_r3 | Switch to 3 S&P calls at 3% each when the champion is in a slump and the S&P is rising | 3 of 4 | +$16,486 |
| v8 | v8: v7 with calls 2% out of the money | 3 of 4 | +$33,238 |
| quiet_hold2_slots | v8 + 2 deep in-the-money S&P calls while quiet, in their own slots (v8 keeps all 5) | 3 of 4 | +$42,890 |
| quiet_hold3_slots | v8 + 3 deep in-the-money S&P calls while quiet, in their own slots (v8 keeps all 5) | 3 of 4 | +$36,951 |
| quiet_hold3_r3_slots | v8 + 3 deep in-the-money S&P calls (3% each) while quiet, in their own slots | 3 of 4 | +$18,712 |
| quiet_hold2_slots_stop3 | v8 + 2 S&P calls while quiet in their own slots, sold on a 3% S&P fall | 3 of 4 | +$40,534 |
| v7 | v7: v6 + 15-day hold, -50% stop, 35-day options | 3 of 4 | +$24,169 |
| risk25 | v7 with 2.5% per trade (no brake) | 3 of 4 | +$59,008 |
| risk4 | v7 with 4% per trade (no brake) | 3 of 4 | +$112,005 |
| brake2 | Brake: halve bets after a 4% dip, until back above it | 3 of 4 | +$15,338 |
| brake25 | Brake: 2.5% bets, halved after a 5% dip | 3 of 4 | +$30,171 |
| brake3 | Brake: 3% bets, halved after a 5% dip | 3 of 4 | +$36,438 |
| brake_quick | Quick brake: halve after a 5% dip, full size once up 2% off the low | 3 of 4 | +$22,315 |
| brake_soft | Soft brake: three-quarter bets after a 4% dip | 3 of 4 | +$35,234 |
| brake_quick25 | Quick brake with 2.5% bets | 3 of 4 | +$30,171 |
| brake_quick3 | Quick brake with 3% bets | 3 of 4 | +$49,503 |
| fixed_short | Always short holds (5 days, no stop) | 3 of 4 | +$23,395 |
| rule_vix | Rule: longer holds with a stop when fear (VIX) is above its 1-year median | 3 of 4 | +$41,695 |
| rule_trend | Rule: short holds when most stocks are above their 50-day average | 3 of 4 | +$42,253 |
| trailing_20 | Whichever exit style did best over the last 4 weeks | 3 of 4 | +$26,293 |
| trailing_40 | Whichever exit style did best over the last 8 weeks | 3 of 4 | +$42,256 |
| learned | A small model learns which exit style suits today's market | 2 of 4 | +$21,417 |
| trend_smooth10 | Breadth rule, smoothed over 10 days so it switches less | 3 of 4 | +$35,896 |
| trend_cut50 | Breadth rule: short holds when over half of stocks are above their 50-day average | 3 of 4 | +$41,674 |
| trend_calm | Breadth rule, but short holds only when the market is also calm (VIX below its median) | 3 of 4 | +$43,216 |
| trend_smooth_calm | Smoothed breadth rule + calm market | 4 of 4 | +$43,698 |
| struct_rule | Rule: single options when options look cheap, credit spreads when dear | 3 of 4 | +$4,380 |
| struct_trailing | Whichever trade type did best over the last 6 weeks | 3 of 4 | +$17,762 |
| trend_quick3 | Breadth rule + 3% bets with the quick brake | 3 of 4 | +$44,576 |
| trend_smooth_quick3 | Smoothed breadth rule + 3% bets with the quick brake | 3 of 4 | +$30,895 |
| cut60_skip55 | Breadth over 60% rule + skip likely-wrong calls | 3 of 4 | +$43,163 |
| cut60_soft | Breadth over 60% rule + soft brake | 3 of 4 | +$35,865 |
| worst_skip60 | Skip trades a small model expects the current version to get wrong (over 60% likely) | 3 of 4 | +$43,788 |
| worst_skip55 | Skip trades the small model thinks are more likely wrong than right (over 55%) | 3 of 4 | +$44,233 |
| worst_flip | Skip when 55-65% likely wrong, trade the opposite way when over 65% | 3 of 4 | +$41,167 |
| earn_1 | Current version + earnings lottery tickets (1% each, bought 2 days before) | 4 of 4 | +$48,999 |
| earn_only | Earnings lottery tickets only (1% each) | 2 of 4 | +$4,391 |
| spy | S&P 500 (SPY), bought and held (reference) | 4 of 4 | +$48,047 |

### Flat quarters

| Version | Name | Quarters won | Total gain or loss |
| --- | --- | --- | --- |
| v11 | v11: the version trading now | 2 of 3 | +$3,773 |
| v9 | v9: v8 with 2.3% per trade (was 2%) | 2 of 3 | +$6,557 |
| risk3 | v7 with 3% per trade (no brake) | 2 of 3 | +$9,215 |
| risk5 | v7 with 5% per trade, the contest maximum (no brake) | 1 of 3 | -$1,574 |
| trend_cut60 | Breadth rule: short holds only when over 60% of stocks are above their 50-day average | 3 of 3 | +$17,443 |
| earn_075 | Current version + earnings lottery tickets (0.75% each) | 2 of 3 | +$13,613 |
| index_qqq_70 | Plus a QQQ call (2%) only in very broad calm rallies (breadth over 70%, VIX under 18) | 2 of 3 | +$2,966 |
| fix_streak_qqq70 | Pause 5 days after 2 stops in a row + QQQ call in very broad calm rallies | 1 of 3 | +$418 |
| form_switch | Switch to S&P calls when the champion lost money over 3 months and the S&P is rising (2 month-ends in a row) | 2 of 3 | +$5,492 |
| form_switch_half | Half-switch: as above, but the champion keeps trading at half size | 2 of 3 | +$6,416 |
| form_switch_r3 | Switch to 3 S&P calls at 3% each when the champion is in a slump and the S&P is rising | 2 of 3 | +$5,088 |
| v8 | v8: v7 with calls 2% out of the money | 2 of 3 | +$6,653 |
| quiet_hold2_slots | v8 + 2 deep in-the-money S&P calls while quiet, in their own slots (v8 keeps all 5) | 1 of 3 | -$1,013 |
| quiet_hold3_slots | v8 + 3 deep in-the-money S&P calls while quiet, in their own slots (v8 keeps all 5) | 1 of 3 | -$7,008 |
| quiet_hold3_r3_slots | v8 + 3 deep in-the-money S&P calls (3% each) while quiet, in their own slots | 2 of 3 | +$4,869 |
| quiet_hold2_slots_stop3 | v8 + 2 S&P calls while quiet in their own slots, sold on a 3% S&P fall | 1 of 3 | -$2,636 |
| v7 | v7: v6 + 15-day hold, -50% stop, 35-day options | 2 of 3 | +$4,373 |
| risk25 | v7 with 2.5% per trade (no brake) | 2 of 3 | +$15,815 |
| risk4 | v7 with 4% per trade (no brake) | 2 of 3 | +$41,082 |
| brake2 | Brake: halve bets after a 4% dip, until back above it | 1 of 3 | +$5,637 |
| brake25 | Brake: 2.5% bets, halved after a 5% dip | 2 of 3 | +$15,782 |
| brake3 | Brake: 3% bets, halved after a 5% dip | 2 of 3 | +$19,649 |
| brake_quick | Quick brake: halve after a 5% dip, full size once up 2% off the low | 2 of 3 | +$9,193 |
| brake_soft | Soft brake: three-quarter bets after a 4% dip | 2 of 3 | +$12,492 |
| brake_quick25 | Quick brake with 2.5% bets | 2 of 3 | +$15,782 |
| brake_quick3 | Quick brake with 3% bets | 2 of 3 | +$20,898 |
| fixed_short | Always short holds (5 days, no stop) | 3 of 3 | +$10,595 |
| rule_vix | Rule: longer holds with a stop when fear (VIX) is above its 1-year median | 3 of 3 | +$14,611 |
| rule_trend | Rule: short holds when most stocks are above their 50-day average | 2 of 3 | +$8,254 |
| trailing_20 | Whichever exit style did best over the last 4 weeks | 2 of 3 | +$11,300 |
| trailing_40 | Whichever exit style did best over the last 8 weeks | 2 of 3 | +$13,620 |
| learned | A small model learns which exit style suits today's market | 3 of 3 | +$6,454 |
| trend_smooth10 | Breadth rule, smoothed over 10 days so it switches less | 2 of 3 | +$7,900 |
| trend_cut50 | Breadth rule: short holds when over half of stocks are above their 50-day average | 3 of 3 | +$11,486 |
| trend_calm | Breadth rule, but short holds only when the market is also calm (VIX below its median) | 2 of 3 | +$7,450 |
| trend_smooth_calm | Smoothed breadth rule + calm market | 2 of 3 | +$8,355 |
| struct_rule | Rule: single options when options look cheap, credit spreads when dear | 2 of 3 | +$888 |
| struct_trailing | Whichever trade type did best over the last 6 weeks | 2 of 3 | +$9,455 |
| trend_quick3 | Breadth rule + 3% bets with the quick brake | 2 of 3 | +$14,217 |
| trend_smooth_quick3 | Smoothed breadth rule + 3% bets with the quick brake | 1 of 3 | +$3,726 |
| cut60_skip55 | Breadth over 60% rule + skip likely-wrong calls | 3 of 3 | +$11,115 |
| cut60_soft | Breadth over 60% rule + soft brake | 3 of 3 | +$9,561 |
| worst_skip60 | Skip trades a small model expects the current version to get wrong (over 60% likely) | 2 of 3 | +$13,933 |
| worst_skip55 | Skip trades the small model thinks are more likely wrong than right (over 55%) | 2 of 3 | +$14,899 |
| worst_flip | Skip when 55-65% likely wrong, trade the opposite way when over 65% | 2 of 3 | +$12,808 |
| earn_1 | Current version + earnings lottery tickets (1% each, bought 2 days before) | 2 of 3 | +$19,138 |
| earn_only | Earnings lottery tickets only (1% each) | 1 of 3 | +$835 |
| spy | S&P 500 (SPY), bought and held (reference) | 3 of 3 | +$10,663 |

### Jumpy quarters

| Version | Name | Quarters won | Total gain or loss |
| --- | --- | --- | --- |
| v11 | v11: the version trading now | 2 of 5 | -$5,406 |
| v9 | v9: v8 with 2.3% per trade (was 2%) | 2 of 5 | -$5,934 |
| risk3 | v7 with 3% per trade (no brake) | 2 of 5 | -$14,955 |
| risk5 | v7 with 5% per trade, the contest maximum (no brake) | 2 of 5 | -$29,165 |
| trend_cut60 | Breadth rule: short holds only when over 60% of stocks are above their 50-day average | 2 of 5 | +$2,988 |
| earn_075 | Current version + earnings lottery tickets (0.75% each) | 2 of 5 | -$2,860 |
| index_qqq_70 | Plus a QQQ call (2%) only in very broad calm rallies (breadth over 70%, VIX under 18) | 2 of 5 | -$6,239 |
| fix_streak_qqq70 | Pause 5 days after 2 stops in a row + QQQ call in very broad calm rallies | 2 of 5 | -$4,956 |
| form_switch | Switch to S&P calls when the champion lost money over 3 months and the S&P is rising (2 month-ends in a row) | 2 of 5 | -$15,656 |
| form_switch_half | Half-switch: as above, but the champion keeps trading at half size | 2 of 5 | -$17,579 |
| form_switch_r3 | Switch to 3 S&P calls at 3% each when the champion is in a slump and the S&P is rising | 2 of 5 | -$4,850 |
| v8 | v8: v7 with calls 2% out of the money | 2 of 5 | -$6,294 |
| quiet_hold2_slots | v8 + 2 deep in-the-money S&P calls while quiet, in their own slots (v8 keeps all 5) | 2 of 5 | -$7,140 |
| quiet_hold3_slots | v8 + 3 deep in-the-money S&P calls while quiet, in their own slots (v8 keeps all 5) | 2 of 5 | -$7,140 |
| quiet_hold3_r3_slots | v8 + 3 deep in-the-money S&P calls (3% each) while quiet, in their own slots | 2 of 5 | -$6,392 |
| quiet_hold2_slots_stop3 | v8 + 2 S&P calls while quiet in their own slots, sold on a 3% S&P fall | 2 of 5 | -$6,657 |
| v7 | v7: v6 + 15-day hold, -50% stop, 35-day options | 2 of 5 | -$12,058 |
| risk25 | v7 with 2.5% per trade (no brake) | 2 of 5 | -$9,612 |
| risk4 | v7 with 4% per trade (no brake) | 2 of 5 | -$25,706 |
| brake2 | Brake: halve bets after a 4% dip, until back above it | 1 of 5 | -$2,194 |
| brake25 | Brake: 2.5% bets, halved after a 5% dip | 2 of 5 | -$9,164 |
| brake3 | Brake: 3% bets, halved after a 5% dip | 2 of 5 | -$9,280 |
| brake_quick | Quick brake: halve after a 5% dip, full size once up 2% off the low | 2 of 5 | -$9,311 |
| brake_soft | Soft brake: three-quarter bets after a 4% dip | 2 of 5 | -$5,304 |
| brake_quick25 | Quick brake with 2.5% bets | 2 of 5 | -$9,164 |
| brake_quick3 | Quick brake with 3% bets | 2 of 5 | -$12,722 |
| fixed_short | Always short holds (5 days, no stop) | 2 of 5 | +$8,911 |
| rule_vix | Rule: longer holds with a stop when fear (VIX) is above its 1-year median | 2 of 5 | -$3,616 |
| rule_trend | Rule: short holds when most stocks are above their 50-day average | 2 of 5 | +$576 |
| trailing_20 | Whichever exit style did best over the last 4 weeks | 2 of 5 | -$8,001 |
| trailing_40 | Whichever exit style did best over the last 8 weeks | 2 of 5 | -$8,471 |
| learned | A small model learns which exit style suits today's market | 2 of 5 | -$2,591 |
| trend_smooth10 | Breadth rule, smoothed over 10 days so it switches less | 2 of 5 | -$4,508 |
| trend_cut50 | Breadth rule: short holds when over half of stocks are above their 50-day average | 2 of 5 | +$5,349 |
| trend_calm | Breadth rule, but short holds only when the market is also calm (VIX below its median) | 2 of 5 | -$441 |
| trend_smooth_calm | Smoothed breadth rule + calm market | 2 of 5 | -$4,626 |
| struct_rule | Rule: single options when options look cheap, credit spreads when dear | 1 of 5 | -$8,232 |
| struct_trailing | Whichever trade type did best over the last 6 weeks | 1 of 5 | -$9,766 |
| trend_quick3 | Breadth rule + 3% bets with the quick brake | 2 of 5 | +$5,984 |
| trend_smooth_quick3 | Smoothed breadth rule + 3% bets with the quick brake | 2 of 5 | -$5,094 |
| cut60_skip55 | Breadth over 60% rule + skip likely-wrong calls | 2 of 5 | +$1,989 |
| cut60_soft | Breadth over 60% rule + soft brake | 2 of 5 | +$5,430 |
| worst_skip60 | Skip trades a small model expects the current version to get wrong (over 60% likely) | 2 of 5 | -$8,362 |
| worst_skip55 | Skip trades the small model thinks are more likely wrong than right (over 55%) | 2 of 5 | -$7,914 |
| worst_flip | Skip when 55-65% likely wrong, trade the opposite way when over 65% | 1 of 5 | -$9,424 |
| earn_1 | Current version + earnings lottery tickets (1% each, bought 2 days before) | 2 of 5 | -$12,714 |
| earn_only | Earnings lottery tickets only (1% each) | 0 of 5 | -$4,757 |
| spy | S&P 500 (SPY), bought and held (reference) | 2 of 5 | +$548 |
