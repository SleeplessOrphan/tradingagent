# The scoreboard

`python -m research.scoreboard` reads the saved five-start-date results (`research/results/multi_start.json`) and
writes `research/results/scoreboard.md` (for people) and `scoreboard.json` (for programs). It runs no backtests.

Each version gets one row: average return, the S&P 500's return over the same days, the ratio between them
(2.00x means we doubled the S&P), the gap to that 2x goal, the worst dip, the share of real-priced trades, the
result from each start date, and on how many start dates it beat the champion (the version in `scores/champion.json`).

A version is labelled "real" only when 90% or more of its trades were priced from real option prices on every start
date. Anything else, including a start date that failed, is "estimated". The opening summary names the closest
"real" version to 2x (or the closest estimated one if none is real).

If the results file is missing, the command says so in plain English and tells you to run `python -m research.multi_start`.

## The second table: every start day

If `research/results/multi_start_wide.json` exists, a second table, "From every start day (28 Dec 2023 to 29 Jan 2024)",
shows each version replayed from all 21 trading days in that window. "Start days counted" is how many days had 90% or
more real-priced trades (the others are left out). "Beat the champion from N of M start days" compares the same start
day, and ties do not count. The opening summary names the best version from those 21 start days and how far its ratio
is from 2.00. If the file is missing, one sentence says so.

## Adding newly promoted versions

`python -m research.scoreboard_refresh` looks at the saved replay file, replays only the promoted versions that have no
row yet (from the same 5 start dates), keeps the old rows as they were, and then rebuilds the scoreboard. If nothing is
missing it says so and only rebuilds the scoreboard. Use it after a new version is promoted.
