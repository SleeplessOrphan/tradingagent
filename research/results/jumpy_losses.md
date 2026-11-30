# Where the champion wins and loses in jumpy markets

The biggest losing group was jumpy quarters: about 49 trades per start date, 27% of them made money, and they lost 9,000 dollars on average. A smarter switch could pause only that group instead of stopping every new trade.

Share of trades priced from real option prices, per start date: 96%, 95%, 96%, 99%, 96%. This counts as real (at least 90%).

Numbers are averaged over the start dates (trades per start date are in the JSON file). Profit or loss is in dollars on the paper account. "Warning on" means at least one of the three warnings was on at the last S&P close before the trade opened. Groups with fewer than 10 trades are marked "too few trades to trust".

## By quarter type

| Quarter | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| smooth | 50.4 | 40% | +38,433 |  |
| flat | 26.2 | 37% | +887 |  |
| jumpy | 48.6 | 27% | -9,000 |  |

## Warning: fast moves

| Warning | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| on | 16.4 | 44% | +3,780 |  |
| off | 108.8 | 33% | +26,540 |  |

## Warning: slide

| Warning | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| on | 8.6 | 49% | +13,530 | too few trades to trust |
| off | 116.6 | 33% | +16,790 |  |

## Warning: not quiet

| Warning | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| on | 48.2 | 35% | +9,534 |  |
| off | 77.0 | 34% | +20,786 |  |

## While a warning is on: calls versus puts

| Type | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| call | 48.2 | 35% | +9,534 |  |
| put | 0.0 | n/a | +0 | too few trades to trust |

## While a warning is on: by stock

| Stock | Number of trades | Share that made money | Total profit or loss | Note |
| --- | --- | --- | --- | --- |
| AAPL | 13.0 | 32% | +4,665 |  |
| MSFT | 17.6 | 34% | -218 |  |
| NVDA | 2.8 | 7% | -2,939 | too few trades to trust |
| QQQ | 14.8 | 45% | +8,027 |  |

