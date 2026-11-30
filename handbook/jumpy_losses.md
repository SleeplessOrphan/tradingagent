# Where the champion wins and loses in jumpy markets

Pausing all new trades during a jumpy warning cost the champion a lot, so some of those trades must make money.
This study finds which ones lose, so a later switch can pause only those.

Run it with `python -m research.jumpy_losses` (add `--source synthetic --years 1` to try it offline).

It replays the champion from the 5 start dates, then sorts every closed trade into groups:

- the quarter type (smooth, flat or jumpy);
- each of the three warnings from `research/jumpy_warning.py` being on or off, using only the S&P close from the
  evening before the trade opened;
- call or put, and stock, for trades opened while a warning was on.

Each table shows the number of trades, the share that made money and the total profit or loss, averaged over the
5 start dates. A group with fewer than 10 trades is marked "too few trades to trust". The results are in
`research/results/jumpy_losses.md` and `.json`. This is research only; live trading does not change.
