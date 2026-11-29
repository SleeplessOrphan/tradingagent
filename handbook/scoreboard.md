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
