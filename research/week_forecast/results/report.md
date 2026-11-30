# Can we forecast next week as calm, flat or jumpy?

Research only. Nothing live changed. Learned from S&P 500 index history from 2005 (Kirsten's choice). Scored only on
the 152 weeks from 30 Dec 2023-5 Jan 2024 to 21-27 Nov 2026. Models were retrained at the start of 2024, 2025 and 2026
on earlier weeks only. Each model was run 5 times and averaged.

## Week labels (the repo's quarter rule scaled to one week)
- Jumpy: daily moves add up to 15%/yr or more, or a fall of 2.25% or more from a high inside the week.
- Flat: not jumpy, and the week ended less than 0.85% up or down.
- Calm: not jumpy, and a steady move bigger than that.
2024-2026 test weeks: 67 calm, 40 flat, 45 jumpy.

## Results on 2024-2026 weeks
| Forecaster | Right | Jumpy weeks caught | Jumpy warnings that were right |
| --- | --- | --- | --- |
| LightGBM, with calendar | 56% | 27 of 45 | 27 of 42 |
| LightGBM, no calendar | 55% | 27 of 45 | 27 of 40 |
| Simple straight-line model | 52% | 19 of 45 | 19 of 35 |
| TFT, no calendar | 51% | 28 of 45 | 28 of 46 |
| TFT, with calendar | 50% | 22 of 45 | 22 of 38 |
| Odds from past week-to-week changes | 49% | 25 of 45 | 25 of 44 |
| "Next week = this week" | 45% | 25 of 45 | 25 of 44 |
| Always guess the most common kind | 30% | - | - |

- Only LightGBM beat "next week = this week" by more than luck (+10.5 points, range +1 to +19).
- The TFT was not better than the simple baselines.
- Calendar inputs (Fed, inflation, jobs, option expiry, holidays, earnings season, big IPOs, elections) did not help either model.
- LightGBM mostly uses the VIX level, distance from the 200-day average and the fall from the 52-week high.

## Caveats
- Inflation and jobs dates before 2019 come from a rule (BLS refused automated downloads); right to the week about 91-93% of the time.
- Nasdaq's calendar shows IPOs once priced. In live use, next week's big IPOs must come from its "upcoming" list.
- 152 test weeks is a small sample; differences of a few points are noise.
