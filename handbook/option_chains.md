# Option chain snapshots (real trading costs)

Kirsten asked on 30 Nov 2026 to measure real trading costs. Daily price bars only show what an option traded at,
not what it costs to buy and sell, so three times each US trading day we save the live quotes.

- **When:** at the US open (about 9:40 am), mid-day (about 12:45 pm) and before the close (about 3:40 pm), New York
  time, so the times move with US daylight saving. Each slot has a retry about 20 minutes later; a slot that is
  already saved is skipped. On days the market is shut nothing is saved.
- **What:** for each of our 23 names, the stock price and quote, then every call and put expiring on a Friday in
  the next 60 days with a strike within 10% of the stock price: bid, ask, their sizes, last trade, implied
  volatility, delta and the day's volume.
- **Where:** `data/vendor/option_chains/<date>_<slot>.csv.gz.enc`, encrypted with the same key as the other market
  data. The public page `research/results/option_spreads.md` only shows counts and the median spread per name.
- **Caveat:** Alpaca's free plan gives the "indicative" feed: about 15 minutes delayed and approximate. Good enough
  to measure typical spreads, not exact to the cent.
- **Run by hand:** Actions > Option chain snapshots > Run workflow (leave slot empty to use the current time).
