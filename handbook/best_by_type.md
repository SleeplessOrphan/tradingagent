# Best technique for each kind of market, from 5 start dates

The market types table shows that some older techniques did better than the version trading now in smooth, flat or
jumpy quarters. That came from one start date, which can be luck. `research/best_by_type.py` picks the top 2
techniques for each kind (never the champion, none twice) and replays them and the champion from 2, 4, 9, 17 and
24 January 2024.

Run it with `python -m research.best_by_type` (add `--source synthetic --years 0.5` for a quick offline test, or
`--top 1` for fewer techniques).

It writes `research/results/best_by_type.json` (saved after each technique) and `best_by_type.md`. For each technique
you see its return, the S&P 500's, the worst dip and the real-priced share from each start date, plus how many of
the 5 start dates it beat the champion. A start date with under 90% real-priced trades is labelled "estimated". If a
replay fails, that row holds a plain-English error and the study carries on.
