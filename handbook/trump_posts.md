# Trump's posts about tariffs, chips and markets (Truth Social)

Posts by Donald Trump on Truth Social about tariffs or chips have moved NVDA and the whole market within minutes.
This loads a free public archive of his posts (CNN keeps one) and keeps the ones on those topics.

- `research/trump_posts.py` downloads the archive from the first address in `SOURCES` at the top of the file
  (later addresses are tried if it fails). It sends a generic User-Agent that names the project only.
- **topic** comes from simple word matching with the lists in `TOPIC_WORDS` at the top of the file: `tariff`,
  `chips` or `market`. Letter case doesn't matter and plurals count. A post about two topics is one row, for
  example `tariff+chips`. Posts on other subjects, with no text, or with no post time are left out.
- **posted_at** is the post time in New York time.
- **usable_day** is the first trading day we could have acted on the post. Our trades go in near the close, so a
  post made before 3:30 pm New York time on a trading day is usable that same day. A post made at 3:30 pm or later,
  or on a weekend or market holiday, is only usable on the next trading day.
- **Half days:** the market closes early, at 1 pm, on the day after Thanksgiving, and on Christmas Eve and July 3rd
  when it is open on them. On those days the cut-off is 12:30 pm, so a 2 pm post counts from the next trading day.
- One-off closures (such as 9 January 2025, a national day of mourning) are not in the shared holiday list, so a post
  from that morning gets that day as its usable day even though nothing traded. That never lets a study see a post
  early, but a study that matches usable days to trading days should move such posts to the next trading day.
- A study must use `known_by(table, day)`, which returns only posts whose usable day is on or before `day`, so it
  never trades on a post it could not yet have seen.
- Run `python -m research.trump_posts` to save `research/results/trump_posts.csv` (posts from January 2024 on) and
  a plain-English `trump_posts.md` with the number of posts per topic per month. If the archive can't be reached,
  the `.md` says so and any earlier CSV is kept.
- The word `market` is broad (it also catches posts like "the housing market"), and simple word matching makes
  mistakes both ways: "chip in" counts as chips, while rarer forms like "tariffing" are missed. A later study
  decides which posts matter. Testing whether these posts help the trading is a later task.
