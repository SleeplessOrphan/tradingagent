# Changelog

Every change made by the auto coding pipeline adds a line here, in plain English.

## Unreleased
- The promotion-check report now says the real reason a rule failed (too few start dates, an average lead that was too small, or both), names the champion it was checked against, and can be reused for other rules (#178).
- New `research/kept_recheck.py` re-runs the four kept signal rules (page views at 1.5x, 2x and 2.5x, and the earnings pause) against today's champion and shows the old verdict beside the new one (#177).
- New `research/scoreboard_refresh.py` replays only the promoted versions missing from the scoreboard (such as v12 to v15) from the 5 start dates, then rebuilds the scoreboard against today's champion (#176).
- The signal verdicts page no longer lists the report index as a test waiting for data, and the 21-start-day report now opens with a two-sentence plain-English summary (#168).
- The Trump posts test now saves its report after each rule, carries on if one rule fails, and shows post counts and trades changed.

- New study `research/curve_switch.py` tests stepping into cash when the champion's own recent results turn bad, replayed on saved money curves (#166).
- The calm-market bigger-bets study (`research/calm_size.py`) now judges each version with the bet-size rule, saves its report after every version, and carries on if one version fails (#165).

- New study `research/bet_size.py` tests the champion with bigger bets (3%, 4% and 5% of the account per trade, never above the contest cap) from the 5 start dates, with a plain-English report and verdict (#164).
- The signal verdicts page has a "Harder check" column showing whether a kept signal also survived the 21-start-day and last-6-months check, and its summary counts how many did (#158).
- New study `research/europe_signal.py` tests skipping the champion's new calls after a big-up Europe opening and new puts after a big-down one, with a plain-English report and verdict (#157).
- New study `research/stacked_signals.py` switches the page-view, earnings and chips rules on together and tests them from the 5 start dates, then compares the result with each rule on its own (#156).
- New study `research/attention_wide_15.py` checks the Wikipedia page-view rule at 1.5 times from all 21 start days and over the last 6 months, and compares it with the saved 2x result (#155).
- New study `research/earnings_wide.py` checks the earnings-report pause from all 21 start days and over the last 6 months, with a plain-English report and verdict (#154).
- The Congress trades loader now tries backup copies of the data, explains in plain words why each address failed, and says what dates the data covers (#141).
- New study `research/attention_gate.py` runs the Wikipedia page-view rule through the official promotion check (real prices, 3 of 5 start dates) and writes a plain-English report, without promoting anything (#140).
- New page of what the AI has cost each month against its limit, by company and by job (#139).
- The signal verdicts page now shows which champion version each test was run against and flags verdicts from an older champion, and new signal tests save that version (#138).
- New study `research/idle_money.py` measures how many of the champion's trading days had no trade open and how much of the account was tied up in trades, overall and by quarter (#137).
- New study `research/put_call_signal.py` checks whether a spike in put buying should make the champion skip new calls ("follow the fear") or new puts ("bet against the fear") for 2 trading days, with a keep / drop / needs more data verdict for each (#127).
- New study `research/chips_wide.py` checks the chips announcement rule from every start day (28 Dec 2023 to 29 Jan 2024) and over the last 6 months, with a still keep / drop / needs more data verdict (#126).
- New: Export and Import buttons on the Switcher page: save the chart, settings and switch dates as a JSON file and load it back, plus a Fine-tune button that tries every nearby day around each switch date and shows the best day and the good range (Kirsten 1 Dec).
- The research report index now has a "Studies with no saved results yet" section listing each study that has never saved a report, with what it does and the command to run it, and its opening paragraph says how many there are (#125).
- The put/call loader now falls back to Cboe's daily market statistics (one day at a time from January 2024) when the old archive files stop before 2024, and its report says which source it used and why a source failed (#124).

- New: practice book "Gap switch" (Kirsten 1 Dec): the Switcher's same-day rule run every night on live prices, log only. It holds the champion, moves to the best of #138, #113 and #62 once the champion made less than 0% over the last 20 trading days, and moves back once those 20 days are above +2%. Also a #113 practice book. Shown in the live trading section (`agent/shadow_crazy.py`).
- New: the Switcher page (`docs/switcher.html`, `agent/switcher.py`, Kirsten 1 Dec): pick any version as the base and any growth candidates; it finds the base's own falling, flat and slow stretches, fills them (with hindsight, with a same-day rule, or at switch dates you place on the chart) and lists every switch date. Candidate curves in `research/results/switcher.json` (`research/switcher.py`). Display only. See `handbook/switcher.md`.
- Changed: the tariff test now only counts major tariff announcements (presidential orders, Section 232/301, reciprocal), not routine anti-dumping or "hours of duty" notices; the announcements summary shows both counts (#123).
- New: the signal verdicts page has a "Waiting for data" section listing tests that could not run because their data is missing, with the reason and a link (#111).
- New: `research/breadth_filter.py` tests skipping the champion's new calls when breadth is below 40% and new puts when it is above 70%, from the 5 start dates (#110).
- New: `research/jumpy_losses.py` breaks down which of the champion's trades win and lose (by quarter type, by each jumpy warning on or off, and calls versus puts and stocks while a warning is on), so the next switch can target only the losers (#109).

- Changed: the insider purchase loader now explains in plain English why an SEC download failed, keeps the quarters that worked, and accepts a `SEC_USER_AGENT` setting (#107).

- New: `research/earnings_days.py` tests pausing a stock's new trades around its own earnings report (two versions) and says keep, drop or needs more data (#97).

- New: `research/attention_wide.py` tests the page-view rule from all 21 start days and over the last 6 months, and says still keep, drop or needs more data (#96).

- New: `research/attention_neighbours.py` tests the page-view rule at 1.5x and 2.5x and shows 1.5x, 2x, 2.5x and 3x side by side, calling the rule steady or fragile (#95).

- New: the scoreboard adds a table from all 21 start days (28 Dec 2023 to 29 Jan 2024) when that study is saved (#94).

- New: `research/put_call.py` loads Cboe's free daily put/call ratio (bets on a fall per bet on a rise), with the
  day it becomes public and a spike number, ready for testing as a signal (#88).
- New: option chain snapshots three times a US trading day (open, mid-day, close, New York time) for our 23
  names, with bid, ask and implied volatility, to measure real trading costs (Kirsten 30 Nov). Prices are saved
  encrypted in `data/vendor/option_chains/`; median spreads per name go in `research/results/option_spreads.md`.
- Fixed a test of the best-technique-per-market-type study that assumed v11 is always the champion. The
  improvement loop promoted v12 on 30 Nov, so the test failed on main and wrongly reverted task #87.
- Added `research/trump_signal.py`: tests skipping new trades around Trump's tariff and chips posts (and on busy
  days with 3 or more posts), dated by each post's usable day, and writes `research/results/trump_signal.md`.
- Added `research/policy_signal.py`: tests skipping new trades for 2 trading days after a tariff announcement (all
  stocks) or a chip export announcement (chip makers), dated by Federal Register publication day, and writes
  `research/results/policy_signal.md`. Research only; live trading is unchanged.
- Added `research/calm_size.py`: tests betting 3% or 4% per trade (instead of the champion's own size) only while no
  jumpy-market warning is on, and writes `research/results/calm_size.md`. Research only; live trading is unchanged.
- Added `research/best_by_type.py`: replays the best techniques for smooth, flat and jumpy quarters (plus the
  champion) from the 5 start dates and says on how many of them each beat the champion.
- The improvement loop and the pipeline now retry starting their next run a few times. On 30 Nov GitHub refused one
  start with a temporary error, and the loop stood still for 8 hours.
- Pipeline back on Sonnet at medium effort (Opus only for the third, escalation round) and $1.50 a task, a day
  early: Kirsten 30 Nov, Opus passed first time about as often as Sonnet after the pipeline fixes but cost 3 times as much.
- Added `research/signal_verdicts.py`: one plain-English page (`research/results/signal_verdicts.md`) with every
  signal test's verdict side by side, kept ones first, showing start dates won, the average change against the
  plain champion in percentage points, the lowest real-priced share and a link to each signal's own report.
- Research runs may now save result files up to 25 MB (was 2 MB). The Federal Register list of tariff and chip
  announcements is public data but bigger than 2 MB, so its run was refused. Plain vendor data is still always refused.
- Added `research/trump_posts.py`: loads Trump's Truth Social posts about tariffs, chips and the stock market from
  a free public archive, in New York time, with the first trading day each post could have been acted on (posts
  from 3:30 pm on, or 12:30 pm on the market's 1 pm half days, or on weekends and holidays, count from the next
  trading day), plus a count per topic per month.

- Added `research/policy_news.py`: loads tariff and chip export announcements from the Federal Register (the US
  government's free official journal) since January 2018, dated by the day they were printed, with a
  plain-English count per quarter since 2024.
- Added `research/attention_signal.py`: tests whether skipping the champion's new trades on a stock for 3 trading
  days after its Wikipedia page views jump (to 2 or 3 times the usual) helps, from the 5 start dates, with the
  number of spike days per ticker since January 2024.

- Added `research/politician_signal.py`: tests whether following the side of Congress members' published trades
  (skip puts after more published buys, skip calls after more published sells, over the last 30 days) helps the
  champion, from the 5 start dates (fewer than 5 published trades for our tickers means "needs more data").
- Added `research/jumpy_switch.py`: tests whether the champion does better if it stops opening new trades while
  one of the three jumpy-market warnings is on (open trades carry on), from the 5 start dates, with each switch
  rule written out in plain English.
- Added `research/insider_signal.py`: tests whether skipping the champion's put trades for 30 days after company
  insiders were reported buying their own stock helps, from the 5 start dates (fewer than 5 qualifying purchases
  means "needs more data").
- Added `handbook/glossary.md`: a plain-English, alphabetical glossary of the trading words our reports use,
  linked from the README and the pipeline page.
- Pipeline: until 1 December every agent uses Opus at high effort (Kirsten has promo credit to use up), with
  a $5 per-task limit. Back to Sonnet and $1.50 on 1 December.
- Pipeline: the "monthly AI budget reached" pause now lifts itself when the next month starts, instead of
  waiting for someone to close it. Pauses opened by hand are left alone.
- Added `research/report_index.py`: builds one plain-English page (`research/results/README.md`) listing every
  research report with its title, summary, verdict and date, and flagging reports with no beginner summary.

- Added `research/jumpy_warning.py`: measures how many days into a jumpy quarter three simple daily warnings
  first fire, and how often they fire in smooth or flat quarters (false alarms).

- Added `research/crowd_attention.py`: loads daily Wikipedia page views for our 5 tickers as a free measure of
  crowd interest, with a spike number and the day each count became public (no peeking ahead).

- Added `research/politician_trades.py`: loads Congress members' stock trades dated by the day they were
  published (up to 45 days after the trade), so later studies cannot peek ahead.

- Added `research/fed_days.py`: a study that tests skipping new trades the day before, and the day of, Fed, inflation
  and jobs announcements (three variants, each with a keep / drop / needs more data verdict).

- Added `research/signal_test.py`: a fair with-and-without test for any signal. It trades the champion plain and with
  the signal from the 5 start dates, then says keep, drop or needs more data in plain English.

- Pipeline: the coder may now delete files (`git rm`) and is told not to leave debug files behind (task #46 lost a
  round because it could not delete two empty debug files).
- Pipeline: real-price studies no longer cancel each other while waiting to run (one queue per study).
- Added `research/insider_buys.py`: loads company insider share purchases (SEC Form 4) dated by the day they became
  public, so later studies cannot peek ahead.
- Pipeline: an approved task whose PR clashes with main now catches up with main up to 3 times (was once).
  Task #40 stalled because main moved twice while it was being checked.
- Pipeline: fixed the research-run safety check, which failed every real-price study after it had finished
  (tasks #37 and #39), so their results were never saved.
- Pipeline: a task now gets at most 3 coder rounds (2 on the normal model, 1 on the stronger one), then it
  stops and is looked at instead of spending more. Test samples must be saved by the test writer in
  `tests/fixtures/issue_<N>/` (task #40 spent 4 rounds on a sample the coder was not allowed to save).
- Added `research/market_types.py`: a plain-English list of every quarter since 2024 labelled smooth, flat or
  jumpy, with how each real-priced version did in each kind (`research/results/market_types.md` and `.json`).
- The Tests workflow now runs on pushes only, so pipeline task PRs no longer show "awaiting approval from a
  maintainer" (the pipeline's own `unit` check tests them).
- Added a scoreboard, `research/scoreboard.py`, that turns the five-start-date results into one plain-English table
  of every version against the S&P 500 (`research/results/scoreboard.md` and `.json`).

- Pipeline: when the coder says a test is wrong and the adversary checks it and keeps it, the task no longer
  stalls waiting for a person. The adversary's ruling stands: CI runs again and the reviewer decides (or the
  coder gets one more round to make the tests pass).
- Pipeline: if the reviewer crashes before it starts (nothing spent, no verdict), the review now runs again
  (at most twice per commit) instead of sending the task back to the coder as if the code were wrong.
- Added the project spec (`spec/app.md`), the progress page (`spec/progress.md`), the pipeline settings
  (`models.yaml`) and a one-page project map for AI agents (`CLAUDE.md`).
- Added a study, `research/multi_start.py`, that replays every promoted version from 5 start dates in January 2024
  and saves the results to `research/results/multi_start.json`.
