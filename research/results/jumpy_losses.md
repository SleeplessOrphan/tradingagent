# Where the champion wins and loses in jumpy markets

The biggest losing group was jumpy quarters: about 2 trades per start date, 0% of them made money, and they lost 1,910 dollars on average. A smarter switch could pause only that group instead of stopping every new trade.

Numbers are averaged over the start dates (trades per start date are in the JSON file). Profit or loss is in dollars on the paper account. "Warning on" means at least one of the three warnings was on at the last S&P close before the trade opened. Groups with fewer than 10 trades are marked "too few trades to trust".

## By quarter type

| Quarter | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| smooth | 0.0 | n/a | +0 | too few trades to trust |
| flat | 0.0 | n/a | +0 | too few trades to trust |
| jumpy | 1.6 | 0% | -1,910 | too few trades to trust |

## Warning: fast moves

| Warning | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| on | 1.6 | 0% | -1,910 | too few trades to trust |
| off | 0.0 | n/a | +0 | too few trades to trust |

## Warning: slide

| Warning | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| on | 0.6 | 0% | -785 | too few trades to trust |
| off | 1.0 | 0% | -1,125 | too few trades to trust |

## Warning: not quiet

| Warning | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| on | 1.6 | 0% | -1,910 | too few trades to trust |
| off | 0.0 | n/a | +0 | too few trades to trust |

## While a warning is on: calls versus puts

| Type | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| call | 1.6 | 0% | -1,910 | too few trades to trust |
| put | 0.0 | n/a | +0 | too few trades to trust |

## While a warning is on: by stock

| Stock | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| NVDA | 1.0 | 0% | -1,125 | too few trades to trust |
| QQQ | 0.6 | 0% | -785 | too few trades to trust |

