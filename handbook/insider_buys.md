# Insider purchases

When a company's own director, officer or 10% owner buys its shares on the open market, they must tell the SEC
(Form 4), sometimes weeks after the trade. `research/insider_buys.py` loads these purchases and dates each one
by its **filing date**, the day it became public.

- `known_by(table, day)` returns only purchases already public on that day, so a study can't peek ahead.
- `python -m research.insider_buys` downloads the free SEC quarterly files (2023 Q4 onwards) for our trading
  universe and saves `research/results/insider_buys.csv` and a plain-English summary `insider_buys.md`.
