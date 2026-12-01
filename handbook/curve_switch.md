# Switch to cash when the champion's results turn bad

`research/curve_switch.py` replays the champion's saved money curve (from `research/results/switcher.json`).
When its own result over the last 10 or 20 trading days drops below -3% or -5%, the next day onwards the money
sits in cash. It goes back in the day after that result climbs above 0%. All four settings are shown.
Each gets "keep", "drop" or "needs more data" across 5 start dates in January 2024.

This is a quick replay, not a full backtest. A keeper needs a full real-price backtest next.

Run: `python -m research.curve_switch` (writes `research/results/curve_switch.md` and `.json`).
