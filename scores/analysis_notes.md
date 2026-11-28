# Analysis of the champion's weak spots (written by Claude for Kirsten, 2026-11-28; no last-six-months numbers)

The champion (LightGBM + trailing-volatility stand-aside filter, buying single calls/puts) made almost all of its
profit from June 2024 to February 2025 (+25% while the S&P made +17%) and went roughly flat from February 2025 on
while the S&P kept rising. What the backtest trades show:

1. Lottery-ticket payoff: the median trade loses ~$50; the 10 best trades made more than the whole profit.
2. Wins shrank: average win vs average loss was ~2:1 in mid 2024 - early 2025, ~1.1:1 from September 2025.
3. Accuracy of traded signals fell from ~59-64% (to August 2025) to ~54% (September 2025 - May 2026).
4. The volatility filter stood aside on 32-35% of days after the April 2025 crash (26% before), and it made only
   8 trades from February to June 2025, missing the rebound.
5. Every one of the 180 trades was a call: P(up) never went below ~0.47, so it never bets on falls.
6. Little money at work: ~2% risk per trade, max 5 open; the account value did not change on 32% of days.
7. All trades are closed after 5 days (hold_days); trading costs (~3% each way on the premium) add up to roughly
   the size of the profit over three years.
8. By symbol: AAPL made the most; SPY single options lost money overall.

Directions worth trying: let winners run / cut losers (longer holds, stop at -50% of premium), more risk per trade
within the 5% ceiling and more open positions, a looser or faster-recovering volatility filter, more frequent
retraining or regime features, centring P(up) on the base rate so puts are possible, and treating SPY differently
(skip it, or trade it with spreads). Combining two or more of these is encouraged.
