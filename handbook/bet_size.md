# Bet size test

**Bet size** is how much of the account we risk on each trade. The idle-money report showed most of the account sits unused, so this study asks: what if every trade were bigger?

Run it with `python -m research.bet_size` (add `--sizes 0.03,0.04` to pick sizes, `--source synthetic` to try it offline). It trades the champion from the 5 start dates at its own size and at each bigger size, then writes `research/results/bet_size.md` and `bet_size.json`.

- No size goes above the contest's 5% per trade. Ask for more and the report says it was capped.
- The **worst dip** is the biggest fall from a high point. A bigger size cannot be "keep" if any run dipped more than 30%.
- "Keep" also needs a win from at least 3 of 5 start dates, a higher average, and at least 90% real-priced trades.

The study only measures. Changing the live bet size would be a separate decision for Kirsten.
