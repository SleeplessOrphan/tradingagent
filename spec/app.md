---
# The planner ignores this spec while it says `draft`. Kirsten changes it to `ready` to start the pipeline.
status: ready
---

# Trading agent: aims and objectives

An options trading agent on Alpaca paper accounts, entered in a trading contest. This file is the
specification the auto coding pipeline plans its work from. Kirsten owns it: agents can never change it.
Where things stand against each aim is in [`progress.md`](progress.md), which the pipeline rewrites after
every finished task.

## The aims

Each aim has a short id. Every task the planner creates names the aim it serves, so progress can be shown
aim by aim.

### A1. Beat the S&P 500 by 100% (stretch)

Push as hard as the contest rules allow. "Beat by 100%" means our return is at least double the S&P 500's
return (SPY bought and held) over the same days. The headline number is always measured on **real option
prices** and from **several start dates**, never one lucky replay.

### A2. Nothing off the table

Novel and unusual signals are welcome, as long as they are legal, use public data and stay inside the
contest limits. Ideas to test, cheapest first:

- **Politician trades:** Congress members' and officials' disclosed trades (including public filings of
  Trump-linked trades in NVDA). Disclosures can arrive up to 45 days late, so any test must use the date the
  trade was **published**, not the date it was made.
- **Company insiders buying their own stock:** SEC Form 4 filings, usually public within 2 days.
- **Unusual options activity:** sudden large call or put buying ahead of news.
- **Trump's posts and policy announcements:** tariff and chip news that moves NVDA and the market.
- **Retail crowd mood:** for example Google search spikes for a ticker.
- **Fed days and other big scheduled events.**

A signal only counts as an edge if it survives the realistic delay before we could have known it.

### A3. Real prices only, and an edge that holds from most start dates

- A result counts only when at least **90% of its trades** were priced from real option prices
  (January 2024 onwards). Anything else is labelled "estimated" and cannot promote a version.
- A new version must beat the champion from at least **3 of 5 start dates** (2, 4, 9, 17 and 24 January
  2024), because a two-day shift in the start date can move a result by 30 points.
- Longer histories (5 and 12 years) are information only.

### A4. Make money in every market type

Markets are smooth (steady trend), flat, or jumpy. Today's champion earns in smooth and flat quarters and
loses in jumpy ones. The goal is a **switch** that picks the best technique for each kind of market, with
the switch rules written down in plain English: what is measured, the threshold, and what happens when it
trips.

### A5. Spend almost nothing

Free data first. Cheap AI models first. The pipeline has its own small budget (see `models.yaml`), separate
from the improvement loop's $25. Paid data (Databento has about $70 of free credit left) needs Kirsten's OK
for each purchase.

### A6. Explain everything in plain English

Kirsten is a teacher and a beginner trader. Every result, report and dashboard text says what it means in
everyday words, with any jargon explained the first time it appears.

## How work is chosen and sized

- **Small steps, in order.** Each task is one pull request of at most about 300 changed lines and 10 files
  (tests and docs don't count toward the file limit). Bigger ideas are split into a chain of tasks, each of
  which leaves the system working.
- **Each task has acceptance criteria Kirsten could check herself**, such as "the results file shows a row
  for each of the 5 start dates" or "the dashboard shows the new line, labelled with its version". The
  adversary turns these into tests.
- **A full, rolling queue.** The planner keeps up to 12 small tasks queued (`models.yaml` `wave_size`), not
  the whole project. When fewer than 4 are left it reads `progress.md` and tops the queue up, so later work
  uses what was learned.
- **Research first, live changes rarely.** Most work is research: a new signal loader, a measurement, a
  report, a chart. Changes that touch what trades live are rare, small and always wait for Kirsten.

## Two lanes

| Lane | What it covers | Who merges |
| --- | --- | --- |
| Research | New files, research code, tests, reports, charts, docs: anything live trading doesn't run | The pipeline, once every check is green and the adversary approves |
| Live | Any change to a file that the daily trading run, the loss guard or the health check loads, or to `requirements.txt` | **Kirsten.** The pipeline gets it ready and asks her on the alerts issue |

The lane is worked out from the files the change actually touches, not from what the task said it would do.

## Rules no task may break (protected)

Agents can never change these files. A change to any of them fails the `protected-files` check and stops
the task. Kirsten (or a thread working with her) changes them by hand.

- **The champion and its record:** `scores/champion*.json`, `scores/champion_history.json` (and every other
  saved score in `scores/`, which the workflows write), the promoted models in `agent/models/challengers/`,
  and the live state in `state/`. Pipeline studies save their results in `research/results/` instead.
- **Risk limits and the daily guard:** `agent/config.py`, `agent/risk.py`, `agent/guard.py` (the -4% daily
  close-all rule inside the contest's 5% maximum daily loss).
- **Gate rules and scoring:** `agent/scoring.py` and `agent/improve/` (real prices only, at least 90% real,
  3 of 5 start dates, the last 6 months must hold).
- **Real-price data rules:** `agent/real_options.py` (how real option prices are found and counted).
- **The pipeline itself:** `.github/`, `scripts/`, `prompts/`, `spec/`, `models.yaml`, `CODEOWNERS`.
- **Data and logs:** everything under `data/`, `logs/` and the generated dashboard in `docs/`.
- **Existing tests:** agents may add new test files but never edit or delete an existing one.

Also never allowed, on any branch:

- Plain copies of market data we don't own (Alpaca or Databento option prices). Only the encrypted copy in
  `data/vendor/` may be committed. The `vendor-data` check enforces this.
- The generated dashboard files `docs/data.json` and `docs/index.html` in a pull request. The `no-generated`
  check enforces this.
- Real orders. Everything is paper trading, and agent jobs never get the Alpaca keys.

## Where the pipeline does not run

The contest fork (created after the practice week that starts Monday 30 November 2026) is frozen. The
pipeline only runs in `SleeplessOrphan/tradingagent` and only while the repository variable `PIPELINE_ON`
is `true`. A fork has neither, so nothing runs there even if the workflow files are copied.

## Workstreams

Each workstream becomes a chain of small tasks. The planner takes them roughly in this order, but may
interleave them when a later one is cheap and useful.

### W1. A scoreboard against the aims (A1, A3, A6)

As Kirsten, I want one plain-English results table so that I can see how far each version is from
"double the S&P" on real prices and from several start dates.

Acceptance criteria:
- Given saved results on main, when the scoreboard is built, then a file lists each version with its return,
  the S&P's return over the same days, the ratio between them, the worst dip, and the share of real-priced
  trades.
- Each row says whether it is "real" (90% or more real-priced trades) or "estimated".
- Each row shows the result from each of the 5 start dates and how many of them beat the champion.

### W2. Free public signals, one at a time (A2, A3, A5)

As Kirsten, I want each "crazy" idea tested properly so that we only keep the ones with a real edge.

Acceptance criteria, for each signal:
- A loader reads the free public source into a table with the date each item became **public**.
- An offline test with a small saved sample proves the loader never uses information before its
  publication date.
- A study compares trading with and without the signal, on real option prices, from the 5 start dates, and
  writes a short plain-English verdict ("keep", "drop" or "needs more data") with the numbers behind it.

### W3. Jumpy markets and the switch (A4, A3)

As Kirsten, I want a documented switch that picks a technique for smooth, flat and jumpy markets so that
the agent stops losing money in jumpy quarters.

Acceptance criteria:
- A labelled list says which quarters since January 2024 were smooth, flat or jumpy, and how each label
  was measured.
- For each market type, a table compares the techniques already tried on real prices.
- The switch rules are written in plain English, with the thresholds, and a backtest shows the switched
  version against the champion from the 5 start dates.

### W4. Plain-English reporting (A6)

As Kirsten, I want every new result to explain itself so that I don't need to ask what a number means.

Acceptance criteria:
- Every research report starts with a two-sentence summary a beginner understands.
- Every chart line is labelled with its version.

## Non-goals

- Changing the champion, the risk limits, the gate or the daily guard (these are protected; see above).
- Anything that runs in the contest fork.
- Paid data or paid APIs without Kirsten's OK.
- Real-money trading.

## Constraints

- Python 3.12, pytest. Code lives in `agent/` (the trading system) and `research/` (studies that live
  trading never loads).
- Agent jobs build and test code **offline**: tests use small saved samples or synthetic prices, never the
  network and never the private price data. Real-price studies run after the merge in the
  `research-run` workflow, which unlocks the encrypted data and saves the results under `research/results/`.
- Docs for people live in `handbook/` and `CHANGELOG.md`. `docs/` is the generated dashboard.
