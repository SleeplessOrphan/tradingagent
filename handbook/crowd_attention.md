# Crowd attention (Wikipedia page views)

Wikipedia shares how many people read each article every day, for free. When lots of people suddenly read
about Nvidia, that is a sign of crowd interest.

- `research/crowd_attention.py` loads daily views for our 5 tickers (SPY and QQQ use the S&P 500 and Nasdaq-100
  articles).
- **spike** = a day's views divided by the average of the 28 days before it. 1.0 is normal, 4.0 is four times usual.
- A day's count is only published after the day ends, so it is "available" the next day. Use
  `known_by(table, day)` so a study never sees numbers early.
- Run `python -m research.crowd_attention` to save `research/results/crowd_attention.csv` and a plain-English
  `.md` listing the biggest spikes per ticker.
