# Replaying every version from five start dates

A single replay can swing a lot if the start date moves by a couple of days, so one good run proves little.
`research/multi_start.py` replays every promoted version (v5, v6, v7, ...) starting on 2, 4, 9, 17 and 24 January 2024.

Run it with `python -m research.multi_start` (add `--source synthetic --years 0.5` for a quick offline test,
`--only v8,v9` for some versions).

It writes `research/results/multi_start.json`. For each version and start date you get the return, what the S&P 500
did over the same days, the worst dip, the number of trades and the share of trades priced from real option prices
(empty when prices were estimated). If a replay fails, that row holds a plain-English error and the study carries on.
The file is saved after each version, so a run that is stopped early keeps what it finished.
