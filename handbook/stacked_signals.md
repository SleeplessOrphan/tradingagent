# Stacked signals: the kept rules together

Three small rules each helped the champion a little on their own: pause new trades after a spike in Wikipedia page views, pause a stock's new trades the day before and the day of its earnings report, and pause chip stocks after a chips announcement. This study switches all three on at once and asks: do the gains add up, or do they overlap because the rules skip the same trades?

Run it with `python -m research.stacked_signals` (options: `--source`, `--years`). It uses the same with-and-without test as every other signal, from the 5 start dates on real prices.

If one rule's input file is missing, that rule is left out and the report names it. The report is saved as `research/results/stacked_signals.md`. It starts with a two-sentence summary, then the keep / drop / needs more data verdict, the 5 start-date rows, and a table comparing the combined change with each rule's own saved change. Nothing is promoted and live trading is not touched.
