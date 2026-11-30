# Breadth filter test

**Breadth** is the share of big stocks trading above their average price of the last 50 days. High means a broad
rally; low means a weak or falling market.

This study asks whether the champion does better if it skips its riskiest bets: calls when few stocks are rising,
and puts when most are. Three versions are tested: (1) skip new calls when breadth is below 40%, (2) skip new puts
when breadth is above 70%, (3) both. Each uses only that evening's breadth. Trades already open run as usual.

Run it with `python -m research.breadth_filter` (`--source synthetic --years 1` works offline). The report is
`research/results/breadth_filter.md`. A rule is kept only if it wins from 3 of the 5 start dates and the runs are
at least 90% real-priced. Nothing here changes live trading.
