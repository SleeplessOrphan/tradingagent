# Bigger bets only while the market is calm

**What it is:** a research test. The champion normally risks a small share of the account on each trade. Here we try
risking more (3% or 4%) on days when no jumpy-market warning is on, and the champion's usual size on days the warning is on.

**The warnings** come from `research/jumpy_warning.py`: "slide" (the S&P closed more than 5% below its 60-day high)
and "fast moves" (the S&P's daily moves over 20 days are above the jumpy line). They only use S&P closes up to that evening.

**Safety:** no trade ever risks more than the contest's 5%, and every trade still passes the normal risk gate.

**Run it:** `python -m research.calm_size --source synthetic --years 1` (leave out `--source` to use real prices).

**Read it:** `research/results/calm_size.md` opens with a two-sentence summary, then shows each of the three versions
with its verdict (keep, drop or needs more data) and one row per start date, including the worst dip with and without.
Live trading is not changed by this study.

**How it is judged:** bigger bets change how much we risk, not which trades happen, so each version uses the same
verdict rule as the bet-size study (`research/bet_size.py`): keep only if it wins from at least 3 of 5 start dates, its
average is higher, every run is mostly real-priced, and no worst dip is deeper than 30%. The report is saved after each
version (versions not yet run say "Not run yet"), and a version that fails is named in plain words while the rest carry on.
