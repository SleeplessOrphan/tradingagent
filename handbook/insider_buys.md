# Insider purchases

When a company's own director, officer or 10% owner buys its shares on the open market, they must tell the SEC
(Form 4), sometimes weeks after the trade. `research/insider_buys.py` loads these purchases and dates each one
by its **filing date**, the day it became public.

- `known_by(table, day)` returns only purchases already public on that day, so a study can't peek ahead.
- `python -m research.insider_buys` downloads the free SEC quarterly files (2023 Q4 onwards) for our trading
  universe and saves `research/results/insider_buys.csv` and a plain-English summary `insider_buys.md`.
- Each quarter is downloaded on its own. A refused or failed quarter is listed under **Downloads** in the
  summary with a plain reason and the loader carries on; quarters that worked are still saved. "Not published
  yet" (a 404) is not a failure.
- If the SEC refuses (403), it wants automated downloads to name a contact. Set the environment variable
  `SEC_USER_AGENT` to a project name and an address you choose. Its value is never printed or saved.
