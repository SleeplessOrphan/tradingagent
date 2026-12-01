# Progress against the aims

This page shows where the project stands against each aim in [`app.md`](app.md). The pipeline rewrites the
"Pipeline work" part after every finished task. The "Measured so far" part is kept as written until a person
or a finished task updates it.

<!-- measured:start -->
## Measured so far (29 November 2026)

| Aim | Where we are | Gap |
| --- | --- | --- |
| A1. Double the S&P | Champion v9 made about +37% on real option prices (Jan 2024 to Nov 2026) against the S&P's +58% over the same days. | We are behind the S&P, not ahead of it. Doubling it means about +116%. |
| A2. Novel signals | None tested yet. Politician trades, insider buying, unusual options activity, Trump posts, search spikes and Fed days are listed in the spec. | Every idea is still untested. |
| A3. Real prices, many start dates | The gate promotes only on real prices (90% of trades or more) and only if a version wins from 3 of 5 start dates. Across those 5 dates v9 averaged +23.0% and v10 +16.1%. | A single replay can move 30 points with a 2-day shift, so one good run proves nothing. |
| A4. Every market type | v9 and the credit spreads earn in smooth and flat quarters and lose in jumpy ones. Spreads, put selling and calendars all did worse than single calls on real prices. | No switch for jumpy markets yet. |
| A5. Spend almost nothing | Improvement loop: $11.75 of its $25 used. Databento: $55 of the $125 free credit used. Pipeline: $0 so far. | |
| A6. Plain English | Dashboard rewritten for a beginner. Eight dashboard sections are marked "Old, being redone" until the 5-6 December rebuild. | |
<!-- measured:end -->

<!-- pipeline:start -->
## Pipeline work

_Updated 1 December 2026, 23:03 UTC by the pipeline. Spec status: `ready`._

- Waiting in the queue: 7. Being worked on: 0. Waiting for Kirsten's merge: 0. Stalled: 0.
- AI spend this month: $19.52 of the $10 limit.

### A1. Beat the S&P 500 by 100% (stretch)

- ✅ #38 Build a plain-English scoreboard of every version against the S&P: There is now a plain-English scoreboard that shows how close every version is to doubling the S&P 500, from all five start dates. 
- ✅ #85 Test bigger bets on the champion only while no jumpy-market warning is on: There is now a test of betting bigger on the champion only while no jumpy-market warning is on, with a report ready to run on real prices. 
- ✅ #94 Add the 21-start-day results to the scoreboard and build it on real results: The scoreboard now also shows how each version did from all 21 start days, and how far the best one is from doubling the S&P. 
- ✅ #137 Measure how much of the time the champion's money is actually at work: There is now a report showing how many days the champion had no trade open and how much of the account was actually at work. 
- ✅ #156 Test the kept signal rules all switched on together: The three kept rules (page views, earnings, chips) can now be tested switched on together, with a report on whether their gains add up. 
- ✅ #164 Test the champion with bigger bets on every trade: There is now a test of the champion with bigger bets on every trade, showing whether the extra return is worth the deeper dips. 
- ✅ #165 Make the calm-market bigger-bets test save each result and judge size changes fairly: The calm-market bigger-bets test now judges bet-size changes fairly and saves its report after every version, so a cut-short or partly broken run still keeps its results. 
- ✅ #176 Replay the newest versions v12 to v15 from the 5 start dates and add them to the scoreboard: There is now a one-command refresh that adds the newest versions (v12 to v15) to the scoreboard and compares every version against today's champion. 
- ⬜ #188 Replay the newest versions from all 21 start days and add them to the wide results (queued)

### A2. Nothing off the table

- ✅ #40 Load company insider stock purchases by their SEC filing date: There is now a loader for company insider stock purchases, dated by the day each one became public, ready for testing. 
- ✅ #47 Test whether pausing new trades before Fed, inflation and jobs days helps: There is now a study that tests whether skipping new trades just before Fed, inflation and jobs days helps, with a plain-English verdict for each of three variants. 
- ✅ #48 Load Congress members' stock trades by the date they were published: There is now a loader for Congress members' stock trades that dates each one by the day it became public, and it no longer crashes if a download returns junk. 
- ✅ #49 Load daily Wikipedia page views as a free measure of crowd interest: There is now a free daily measure of crowd interest in each ticker (Wikipedia page views), dated by the day it became public, ready for testing. 
- ✅ #53 Test whether company insiders buying their own stock gives the champion an edge: There is now a test of whether skipping bets against a stock for 30 days after its own company insiders publicly bought shares makes the champion more money, judged from the 5 start dates. 
- ✅ #68 Test whether Congress members' published trades give the champion an edge: There is now a test of whether following Congress members' published stock trades helps the champion, which only uses each trade from the day it became public. 
- ✅ #69 Test whether sudden jumps in Wikipedia page views give the champion an edge: There is now a fair test of whether the champion does better by staying out of a stock for 3 trading days after its Wikipedia page views suddenly jump to 2 or 3 times the usual level. 
- ✅ #70 Load tariff and chip export announcements by their Federal Register publication date: There is now a list of every official US tariff and chip export announcement since 2018, each dated by the day the government printed it, ready for testing. 
- ✅ #71 Load Trump's posts about tariffs, chips and markets by the time they were posted: There is now a table of Trump's posts about tariffs, chips and the stock market, each marked with the first trading day we could have acted on it (allowing for weekends, holidays and the market's early-closing half days). 
- ✅ #86 Test whether tariff and chip export announcements give the champion an edge: There is now a test of whether pausing new trades for 2 days after tariff or chip export announcements would have helped the champion, ready to run on real prices. 
- ✖️ #87 Test whether Trump's posts about tariffs and chips give the champion an edge (closed without finishing)
- ✅ #88 Load the daily share of put versus call buying from Cboe's free statistics: There is now a loader for Cboe's free daily put/call ratio (how many bets on a fall were bought for each bet on a rise), with the day each figure became public and a spike number, ready for testing as a signal. 
- ✅ #97 Test whether pausing a stock's new trades around its earnings report helps: There is now a test of whether skipping new trades around each stock's own earnings report helps, with the dates used saved so they can be checked. 
- ✅ #107 Make the insider purchase loader say why the SEC download failed and keep what it got: The insider purchase download now keeps every quarter it can get and explains in plain English why any quarter was refused. 
- ✅ #123 Count only major tariff announcements in the tariff and chips test: The tariff test now pauses only after big tariff announcements (presidential orders, Section 232/301 and "reciprocal" tariff news), not after the routine notices that showed up nearly every day, so the idea gets a fair test. 
- ✅ #124 Make the put/call loader find a Cboe source that covers 2024 onwards: The put/call loader can now fetch Cboe's daily figures from January 2024 onwards, and its report says plainly which source it used or why none worked. 
- ✅ #127 Test whether spikes in put buying give the champion an edge: There is now a study that checks whether a sudden rush of put buying should make the champion skip new calls or new puts for two days, ready to run on real prices. 
- ✅ #141 Make the Congress trades loader say why each source failed and try a backup copy: The Congress trades download now tries backup copies, explains in plain words why any address failed, and says what dates the data covers. 
- ✅ #157 Test whether a big overnight move in Europe gives the champion an edge: There is now a test of whether skipping the champion's new calls or puts after a big overnight move in Europe helps, ready to run on real prices. 
- ✅ #167 Make the Trump posts test save each rule's result and run it on real prices: The Trump posts test now saves its findings after every rule, carries on if one rule breaks, and shows how many posts and trades each rule touched. 
- ⬜ #187 Test whether a big overnight move in Japan gives the champion an edge (queued)
- ⬜ #189 Load daily option trading volume from our saved chain snapshots to spot unusual activity (queued)

### A3. Real prices only, and an edge that holds from most start dates

- ✅ #37 Replay every promoted version from the 5 start dates on real prices: Every promoted version can now be replayed from 5 different January 2024 start dates on real prices, with the results saved side by side. 
- ✅ #46 Build a with-and-without test that checks any signal from the 5 start dates: There is now one fair with-and-without test that checks any signal against the champion from the 5 start dates and says keep, drop or needs more data. 
- ✅ #95 Check whether the Wikipedia page-view rule still helps at nearby spike levels: There is now a study that tests the Wikipedia page-view rule at 1.5 and 2.5 times the usual views and shows all four levels side by side, so we can see whether the rule is steady or just luck. 
- ✅ #96 Check the Wikipedia page-view rule from all 21 start days and over the last 6 months: There is now a harder test of the Wikipedia page-view rule from all 21 start days and over the last 6 months, ending in a plain keep, drop or needs-more-data verdict. 
- ✖️ #108 List the trades that older techniques priced from estimates instead of real option prices (closed without finishing)
- ✅ #126 Check the chip announcement rule from all 21 start days and over the last 6 months: There is now a harder check of the chip announcement rule from every start day and over the last 6 months, ready to run on real prices. 
- ✅ #138 Show which champion version each signal test was run against: The signal verdicts page now shows which champion version each test was measured against and flags the ones that are out of date. 
- ✅ #140 Run the Wikipedia page-view rule through the official promotion check: There is now a study that runs the Wikipedia page-view rule through the official promotion check and reports in plain English whether it passed, without promoting anything. 
- ✅ #154 Check the earnings-report pause from all 21 start days and over the last 6 months: There is now a harder check of the earnings-report pause, from all 21 start days and over the last 6 months, with a plain-English report and verdict. 
- ✅ #155 Check the 1.5x Wikipedia page-view rule from all 21 start days and over the last 6 months: There is now a check of the 1.5x Wikipedia page-view rule from all 21 start days and over the last 6 months, with a line comparing it to the 2x rule. 
- ✅ #177 Re-check the four kept signal rules against today's champion v15: There is now a re-check of the four kept signal rules against today's champion, showing the old verdict beside the new one. 
- ⬜ #179 Run the earnings-report pause through the official promotion check (queued)
- ⬜ #186 Check the Europe big-up rule from all 21 start days and over the last 6 months (queued)
- ⬜ #190 Run the Europe big-up rule through the official promotion check (queued)

### A4. Make money in every market type

- ✅ #39 Write the labelled list of smooth, flat and jumpy quarters since 2024: There is now a plain list of every quarter since 2024 labelled smooth, flat or jumpy, with a table of how each technique already tried on real prices did in each kind. 
- ✅ #50 Measure how early simple numbers warn that a jumpy market has started: There is now a report showing how many days into a jumpy quarter three simple warnings first noticed it, and how often each one cried wolf in calm quarters. 
- ✅ #67 Test whether pausing new trades when a jumpy market is warned of helps the champion: There is now a test of a simple safety switch that stops the champion opening new trades while a "jumpy market" warning is on, run for each of the three warnings from 5 start dates, with each rule written out in plain English. 
- ✅ #84 Replay the best technique for each market type from the 5 start dates: There is now a study that replays the best technique for each kind of market from all 5 start dates and counts how often each beat the champion. 
- ✅ #109 Break down where the champion wins and loses in jumpy markets: There is now a breakdown of which of the champion's trades win and lose in jumpy markets, ready for building a smarter pause. 
- ✅ #110 Test skipping the champion's riskiest trades when few big stocks are rising: There is now a test of whether skipping the champion's calls in weak markets and puts in strong ones helps, ready to run on real prices. 
- ✅ #166 Test a written-down switch to cash when the champion's recent results turn bad: There is now a quick test of a plain-English switch that moves the champion into cash when its own recent results turn bad, ready to run. 
- ⬜ #180 Break down the champion's jumpy-quarter losses by stock and by call or put (queued)

### A5. Spend almost nothing

- ✅ #139 Write a plain-English page of what the AI has cost each month: There is now a plain page showing what the AI has cost each month against its limit, by company and by job. 

### A6. Explain everything in plain English

- ✅ #51 Write a plain-English index of every research report: There is now one plain-English page listing every research report with its summary and verdict, and flagging any report that has no beginner summary. 
- ✅ #52 Add a beginner's glossary of the trading words our reports use: There is now a plain-English glossary page that explains, in alphabetical order, every trading word our reports use, linked from the README and the pipeline guide. 
- ✅ #83 Write one plain-English page of every signal's verdict so far: There is now one short page that lists every signal idea tested so far, whether it was kept or dropped, and how it did against the plain champion. 
- ✅ #111 Show which signal tests are still waiting for their data on the verdicts page: The verdicts page now has a "Waiting for data" section that lists which signal tests have not run yet and why. 
- ✅ #125 List the studies that have never saved a result on the report index: The research report page now lists every study that has never saved a result, with a plain description and the command to run it. 
- ✅ #158 Show the harder 21-start-day checks on the signal verdicts page: The signal verdicts page now shows, next to each kept signal, whether it also passed the harder 21-start-day check. 
- ✅ #168 Fix two slips on the report pages: a wrong waiting row and a missing summary: Two small fixes on the report pages: the verdicts page no longer shows the report index as waiting for data, and the 21-start-day report now opens with a plain-English summary. 
- ✅ #178 Make the promotion-check report give the real reason a rule failed: The promotion-check report now tells you the real reason a rule failed, and which champion it was checked against.
<!-- pipeline:end -->
