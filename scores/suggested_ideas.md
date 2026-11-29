# Ideas to try (from Kirsten's research, 2026-11-29)

Source: two MIT-licensed hackathon projects (Deflow and Should-AI-Buy). Kirsten said "yes please" to testing them.
Each one must still pass the normal gate on real option prices. Treat them as add-ons to the champion.

1. Volatility-premium filter (Deflow). Sell credit spreads only when implied volatility is at least realised
   volatility + 2 vol points AND IV rank (where today's implied vol sits in its past-year range) is at least 40%.
   Buy debit spreads only when implied vol is at most realised vol - 1 point and IV rank is at most 55%.
   Otherwise no trade. The challenger sees no option chains, so use VIX (and VIX3M) as the implied-vol input for
   SPY/QQQ, and the 20-day realised vol of the underlying.
2. Default exits for single bought options (Should-AI-Buy): stop at -50% of premium, take profit at +50%,
   exit at 2 days to expiry or less.
3. Default exits for spreads (Deflow): stop at 50% of max loss; take profit at 75% of max profit at 30+ days to
   expiry, tightening to 40% by 7 days; close at 3 days to expiry or less.
4. Strike choice: single options at delta 0.55-0.75 (ideally 0.65) with 14-30 days (ideally 21). Credit spread
   short leg at delta 0.16-0.30, 21-45 days to expiry.
5. Tighter sizing as an overlay: 2% risk per trade, 6% total open risk, 3% per symbol, at most 6 positions.

Results are very sensitive to the start date (a 2-day shift moved v9 from +24% to +54%), so look for
changes that help broadly, not ones that fit one stretch.
