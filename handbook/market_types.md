# Smooth, flat and jumpy quarters

Run `python -m research.market_types` to write `research/results/market_types.md` (and `.json`).

- **Part 1** lists every quarter since January 2024 with its label and the S&P 500 numbers behind it: how far it
  moved, how jumpy its daily moves were (yearly volatility) and its biggest fall from a high. The limits come
  from `agent/quarter_blocks.py`, so they always match the dashboard.
- **Part 2** has one table per kind of quarter: for each version, the quarters it won out of the quarters it
  played, and its total gain or loss. The S&P 500 is shown as a reference row.
- Versions priced only by estimate are left out, and the report says how many.
