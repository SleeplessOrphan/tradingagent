# Congress members' trades

Members of Congress must report their stock trades, but the report can come up to 45 days after the trade.
`research/politician_trades.py` loads these free reports and dates each trade by the day it became public.

- `python -m research.politician_trades` downloads the House and Senate files, keeps our trading universe and saves
  `research/results/politician_trades.csv` plus a plain-English summary `politician_trades.md`. If a file can't be
  reached, the summary says so instead of crashing.
- `known_by(table, day)` returns only trades published on or before `day`, so a study can't use a trade early.
