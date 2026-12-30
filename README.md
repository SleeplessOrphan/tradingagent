# Trading Agent

An AI agent that trades **options** on an **Alpaca paper account**, on its own, every trading day.
It runs on GitHub Actions, so nothing needs to stay switched on.

> Paper trading only. The broker layer refuses to start unless `ALPACA_PAPER=true` and the endpoint is Alpaca's paper API.

> **Auto coding pipeline:** the project's aims are in [`spec/app.md`](spec/app.md) and where things stand against
> each aim is in [`spec/progress.md`](spec/progress.md). How the pipeline plans, builds and checks small tasks:
> [`handbook/pipeline.md`](handbook/pipeline.md).

> **New to the trading words?** Every term our reports use is explained in the plain-English
> [glossary](handbook/glossary.md).

## Where things stand (29 Nov 2026)

In plain words:

- **What trades on Monday:** **v9**, which buys single call or put options on QQQ, AAPL, MSFT and NVDA (not SPY),
  about 2% out of the money, 25 to 50 days before expiry. It risks **2.3%** of the account per trade, holds for up
  to 15 trading days and sells at a 50% loss. It is the version saved in `scores/champion.json`.
- **Why not v10:** v10 was promoted early on 29 Nov, but it had been scored on *estimated* option prices while v9 was
  scored on *real* ones, so the comparison wasn't fair. PR #10 put v9 back. On real prices v10 does only slightly
  better overall, does worse in the flat stretch, and fails the gate. Its record is kept in `scores/champion_history.json`.
- **What "better" means now:** the goal is to **beat the S&P 500** (SPY bought and held over the same days). Every
  backtest result carries `spy_return` so the two sit side by side. On real option prices from January 2024 to
  November 2026, v9 made about +37% and the S&P about +58%. That gap is the main thing still to fix, mostly in the
  flat stretch from mid-2025 to early 2026.
- **Kirsten's rule:** "No model will be promoted on estimated prices ever." The gate that promotes a new version only
  looks at the period where we have real option prices (2 January 2024 onwards). The longer 5- and 12-year
  histories are shown for information but can't promote or block anything, because they rely on estimated prices.
- **A weak stretch is flagged, not blocking** (Kirsten, 2026-11-29): a version that is more profitable overall on real
  prices can still win even if one half-year is more than 0.03 worse; the weak stretch is flagged on the promotion
  and handed to the switching work. The holdout (latest stretch) rule still blocks.

### Real vs estimated option prices, in one paragraph

An option's price is what people actually paid for it. Before 2024 there's no free record of that, so older backtests
**estimate** prices with a formula (Black-Scholes). The estimate turned out to be about twice as generous as real
trades, so a version could look great on estimates and disappointing in reality. From 2 January 2024 we use **real**
daily option prices from Alpaca, saved in `data/real_options/`. A result only counts as "real" when **at least 90%**
of its trades were priced from real data. Anything less is labelled "partly estimated prices: N% of trades real" on
the dashboard.

**The price data itself is not public.** We don't own Alpaca's or Databento's market data, so the repo only holds an
encrypted copy (`data/vendor/real_options.tgz.enc`). Each workflow unlocks it into `data/real_options/` with the
`DATABENTO_API_KEY` secret (`.github/scripts/vendor_data.sh unpack`) and, if new prices were downloaded, locks the
updated copy back up (`pack`). `data/real_options/` itself is git-ignored. If that secret is ever changed, the
encrypted copy has to be re-made with the new key first, or backtests fall back to estimated prices (they warn, they
don't stop). A plain copy of all vendor data is kept in the project's private folder.

## How it decides

1. **Data** (`agent/data.py`): daily prices from Alpaca (free IEX feed), with Yahoo Finance as a fallback.
2. **Forecast**: each day the model predicts whether each stock will be higher in 5 trading days, as P(up). All
   models use the same simple signals (1/5/20-day returns, gaps to the 10/50-day averages, 20-day volatility, vol
   ratio, RSI, and known future dates such as Fed meetings and earnings). Every model **learns** from 23 tickers
   (`TRAIN_UNIVERSE` in `agent/config.py`) over 7 years, but only **trades** the watchlist. v9's forecaster is a
   small LightGBM model that also stands aside when a stock is unusually jumpy (volatility above its usual 75th
   percentile). The built-in models are:

   | Key | Model | File | Retrained |
   |---|---|---|---|
   | `logreg` | Logistic regression (baseline) | `agent/model.py` | every run |
   | `lightgbm` | LightGBM gradient-boosted trees, small and heavily regularised | `agent/models/lgbm.py` | every run |
   | `tft` | Temporal Fusion Transformer (compact, CPU), looking at the last 30 days per ticker | `agent/models/tft.py` | weekly, cached in `state/tft_model.pt` |

   Versions the loop has promoted live in `agent/models/challengers/`.
3. **Strategy** (`agent/strategy.py`): P(up) at or above 0.58 means a bullish trade, at or below 0.42 a bearish one,
   anything in between means no trade. Each version carries its own settings (trade type, strikes, days to expiry,
   holding time, stops, size). v9's settings are in "Where things stand" above; the defaults in `StrategyParams`
   (debit spreads, 21 days, 2% per trade) are only the starting point.
4. **Risk limits** (`agent/risk.py`, `agent/config.py`). The contest ceilings in `RiskLimits` can't be loosened by any
   version: at most 5% of the account can be lost on one trade, 10 open trades, 25% at risk in total. On top of that:
   - the **daily loss guard** closes everything at **-4%** on the day (see below);
   - options are closed with 2 days or less to expiry, so they are never exercised;
   - a version may choose tighter limits (v9: 2.3% per trade, 5 open trades, no new trades after -3% on the day).
5. **Health checks** (`agent/health.py`): before new trades, a kill switch checks for stale prices, failed runs and
   positions that don't match Alpaca. Since PR #5 it acts only where the problem is: one bad forecast skips only that
   stock, and a positions mismatch the run fixes itself no longer blocks the day.
6. **Gap watch, practice week only** (`agent/gapwatch.py`, PR #8): every time the agent looks up the option it is about
   to buy, it logs the gap between the buy and sell price next to that stock's normal gap, in `logs/gapwatch.csv`. It
   marks an entry "would skip" when the gap is more than twice normal **and** over 15%. **It does not change any
   trade.** Practice week's real quotes will show whether skipping those entries is worth it.
7. **Orders** (`agent/broker.py`): limit orders near the middle price to open, market orders to close.
8. **Log** (`agent/log.py`): every forecast, order, fill, exit, skip, balance and error goes to `logs/*.csv`. Open
   positions are kept in `state/positions.json`. The workflow commits both after each run.

### The three paper accounts

| Account | What it does | Needs |
|---|---|---|
| 1 | v9, exactly as the backtest describes | `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` |
| 2 | Copies account 1's trades; an AI Judge panel may only change the **size** of each one | `ALPACA_API_KEY_2` / `ALPACA_SECRET_KEY_2` |
| 3 | Copies account 1; three cheap AIs vote on each trade (`agent/debate.py`) | `ALPACA_API_KEY_3` / `ALPACA_SECRET_KEY_3` |

Accounts 2 and 3 are skipped until their secrets exist. Details of account 2 are at the end of this file.

## Backtest

`agent/backtest.py` replays the past walk-forward:
- the model is refit every 21 trading days using only rows whose 5-day outcome was already known (no look-ahead; covered by tests);
- a forecast from day *d*'s close is traded at day *d+1*'s open;
- option prices are **real** from 2 January 2024 (`BACKTEST.option_prices = "real"`, `real_prices_from`): single
  options are priced from real Alpaca option bars. Missing contracts are downloaded when Alpaca keys are set, and the
  client waits out Alpaca's rate limits instead of quietly falling back. Before 2024, for spreads, and on days a
  contract didn't trade, the backtest falls back to the Black-Scholes **estimate** (trailing 20-day volatility × 1.15,
  plus 3% slippage each way);
- every result has a `pricing` block (how many trades were real-priced) and `spy_return` (the S&P over the same days);
- the same risk limits and daily loss guard as live trading apply.

To use estimates everywhere for one run: env `AGENT_OPTION_PRICES=model`.

**Score** (`agent/scoring.py`): return − 0.25 × worst dip. Profit counts most (Kirsten, 28 Nov: "maximise profit").

It reports accuracy, total return, CAGR, worst dip, Sharpe, trade count and win rate, for the full period, for each
of 6 walk-forward windows, and for the last window (the **holdout**, which the loop's planner never sees).

## Setup

1. Create a **new** Alpaca paper account ($100,000) and generate paper API keys.
2. In the GitHub repo: Settings → Secrets and variables → Actions, add `ALPACA_API_KEY` and `ALPACA_SECRET_KEY`.
3. Make sure Actions has write access (Settings → Actions → General → Workflow permissions → Read and write).
4. Run **Backtest** (Actions tab → Backtest → Run workflow, tick *save champion*). It compares the three models and saves the winner as `scores/champion_v1.json`.
5. Run **Daily trade** once by hand with *dry run* ticked to check the keys and option chains, then let the schedule take over.

### Schedules (`.github/workflows/trade.yml`)
- 14:45 UTC weekdays: reconcile orders, close due spreads, open new ones (9:45 ET in winter, 10:45 ET in summer).
- 19:30 UTC weekdays: reconcile and close due spreads only.
- Market holidays are skipped via Alpaca's market clock, and entries run at most once per day.
- GitHub's timer often fires hours late. `.github/scripts/run_gate.py` stops those runs in seconds once the market has closed (also for the loss guard, option snapshots, and Improve once the month's AI budget is used). Runs started by hand always go ahead.
- The nightly reports (shadow tracks, scorecard, playbook) are built by the 19:30 UTC run and by hand-started runs from 20:00 UTC, or earlier with *reports* ticked.

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                                       # tests, offline
python -m agent.run_daily --dry-run --source synthetic    # full run, offline, fake prices
python -m agent.backtest --source synthetic --models logreg,lightgbm   # quick compare on fake prices
# with keys exported as ALPACA_API_KEY / ALPACA_SECRET_KEY:
python -m agent.run_daily --dry-run --force               # real chains, no orders
python -m agent.backtest --save-champion                  # real prices, saves champion v1
```

## Layout

```
agent/
  config.py     watchlist, contest risk ceilings, default strategy, backtest and loop settings
  data.py       price loading (Alpaca, Yahoo, synthetic) with a local cache
  model.py      features, labels and the baseline logistic regression
  models/       model registry, LightGBM and TFT, champion lookup and TFT caching
  strategy.py   forecast -> spread idea (debit or credit), strategy settings and their bounds
  live_check.py the champion's live trading vs its backtest
  risk.py       risk gate and exit rules
  pricing.py    Black-Scholes for the backtest
  broker.py     Alpaca paper wrapper (option chains, quotes, multi-leg orders)
  portfolio.py  open spreads in state/positions.json
  backtest.py   walk-forward backtest
  scoring.py    metrics, score, gate and champion files
  log.py        CSV logs in logs/
  run_daily.py  the daily entry point
  improve/      Phase 2 loop: roles, model tiers, AI clients, prompts, guards, evaluation, history
  models/challengers/   challengers promoted by the loop
  dashboard.py  builds docs/index.html
tests/          offline tests (no keys, no network)
logs/ state/ scores/ docs/   written by the agent and committed by the workflows
```

## Phase 2: self-improvement loop

Improvement cycles run **back to back** (`.github/workflows/improve.yml`: each run starts the next) until the AI budget is used, then stop. An hourly schedule only restarts the chain if it breaks; runs never overlap and use a separate queue from trading.

**What the loop may change: anything about forecasting and trading.** A challenger is a forecast model plus, optionally, its own strategy (`strategy = {...}` on the class, see `agent/strategy.py`): debit or credit spreads, strike offset and width, days to expiry, holding period, profit-take and stop-loss exits, entry thresholds, long-only/short-only, position size, confidence-scaled sizing, trades per day, forecast horizon. The backtest and the live run both trade with the champion's strategy.

**What it can't change:** the contest limits in `RiskLimits` (at most 5% of the account at risk per trade, 10 open trades, 25% at risk in total, no new trades after a 5% daily loss; a strategy may pick tighter values), the daily loss guard, the scoring and gate (including the real-prices rule), and the AI budget. Those are code the AIs never touch, so the loop can't improve its score by changing the ruler. Kirsten can change any of it.

Each cycle:

1. **Planner** reads the champion's walk-forward window scores (the holdout window is hidden from it), live trading, the live-vs-backtest check and every past attempt, and proposes **3 ideas**.
2. **Coder** writes **3 variants** of each idea.
3. **Automatic checks** on every variant (`agent/improve/guards.py`): allowed imports only, no file/network/process access; strategy settings within bounds; a **separate process with no API keys** and a time limit; **determinism**; **look-ahead** (predictions up to a date must not move when every later label is flipped and every later price and feature scrambled). If no variant of an idea passes, the coder gets one repair round.
4. Every surviving variant is **backtested** against the champion on the same data. The 3-year walk-forward backtest is split into **6 windows**; the last is the **holdout**. The best candidate of the cycle, chosen on the 5 windows before the holdout, goes forward.
5. **Adversary** tries to break it (look-ahead, overfitting, working around limits). It must approve.
6. **Gate** (`scoring.gate`), the rules a new version must pass to take over. All of them are judged **only on real
   option prices**, from 2 January 2024 (about 2.9 years, split into 6 windows, the last one the holdout):
   - **real prices on both sides:** at least **90%** of the trades of the challenger *and* of the champion must be
     priced from real option bars (`challenger_real_prices`, `champion_real_prices`). A result without pricing
     information fails. This is what stopped v10-style mistakes;
   - **better on average:** the average window score beats the champion's by at least **0.002**;
   - **wins often enough:** better than the champion in at least **3 of the 6** windows;
   - **holds up on unseen data:** no more than **0.01** worse in the holdout;
   - **weaker window flagged, not blocking:** a window more than **0.03** worse (`no_window_much_worse`) is reported
     as a flag on the promotion but no longer stops it (Kirsten, 2026-11-29: one weaker half-year should not stop the
     best overall version; the weak stretch is handed to the switching work). `IMPROVE.window_blocks = True` turns
     the old blocking rule back on. The holdout rule above still blocks;
   - **dips:** worst dip at most **5 points** bigger than the champion's;
   - **not fragile:** profit factor above 1, Sharpe no more than 0.3 below the champion's, and (only when it is not
     more profitable than the champion) a climb-back time no more than 63 trading days longer.

   **Several start dates** (Kirsten, 2026-11-29): moving the replay's first day by just 2 trading days moved v9 from
   +24% to +54%, because the walk-forward model learns from slightly different data and picks other trades. So a
   challenger the adversary approved is replayed from **5 start dates** (0, 2, 5, 10 and 15 trading days after
   2 January 2024, `IMPROVE.multi_start_offsets`). It is promoted only if it passes the rules above from at least
   **3 of the 5** starts *and* its average lead over all 5 is at least the 0.002 margin (`scoring.multi_start_verdict`).
   The details are saved with the attempt as `gate_multi`.

   **Getting real prices for new ideas:** the test runs in a sandbox with no API keys, so AI-written code never sees
   them. The sandbox lists the option prices it couldn't find, the loop downloads them with the Alpaca keys
   (`real_options.fill_wanted`) and tests again, up to 2 times. New prices are committed to `data/real_options/`.

   **5-year check:** still run for a version that passes (`confirm_years`), but **for information only**
   (`confirm_blocks = False`), because those years are mostly estimated prices.
7. A winner is saved to `agent/models/challengers/<key>.py` and **immediately becomes the champion**. The model that **trades** follows the champion up to 4 times a day (`state/live_model.json`). Its latest backtest is kept in `scores/champion_backtest/` for the live check.

**Trade types:** debit spreads, credit spreads or a single bought call/put (`structure` = `debit` | `credit` | `single`). Single options are sized on the premium, so the most a trade can lose stays within the per-trade limit; options are never sold on their own. After each cycle (and at most every 6 hours) the champion is also backtested with all three types side by side (`scores/champion_backtest/structures.json`, shown on the dashboard).

**Known future inputs** (`agent/events.py`): days until / since Fed rate decisions, CPI and jobs reports (official schedules in `agent/event_dates.json`), monthly options expiry, market holidays and company earnings (free, via yfinance; counted only within 20 trading days of the report, as dates are announced a few weeks ahead). All are dates known in advance, so they don't leak the future. The TFT uses them as inputs and challengers can too. IPO dates have no free historical source, so they're not included.

**Intraday checks:** besides the morning run, `trade.yml` checks open positions at 15:45, 16:45, 17:45 and 18:45 UTC and before the close, closing any that hit their profit target or stop loss.

**AI models step up every 24 hours** (`TIERS` in `agent/improve/settings.py`): cheap (Gemini 3.8 Flash, Claude Haiku 5.5, GPT-6 Luna) → mid (Gemini 3.1 Pro, Claude Sonnet 5.5, GPT-6.2 Sol) → strong (Gemini 4 Argon, Claude Opus 5.5, GPT-6.2 Astra). From the second tier on, a tier also hands over early once it has spent its share of the money left, so every tier gets a turn. State is in `scores/escalation.json`.

**Budget:** **a monthly budget**, set by Kirsten: $50 for November 2026, then **$25 a month** from 1 December (`monthly_ai_budget_usd`, `monthly_ai_budget_overrides`). It covers the loop and the live AI Judges, and $5 of each month is kept for the Judges. Before every AI call the loop works out that call's worst-case cost (full output allowance at that model's price on that day). It only makes the call if it still fits, so a month can't go over. When a month's money is used the loop pauses, and it starts again on the 1st, back on the cheap models.

**Live vs backtest** (`agent/live_check.py`, on the dashboard and given to the planner): on the days both cover, compares the champion's live forecasts, trade signals, spreads opened, fill prices and account return with its backtest.

Every attempt, including failures, is appended to `scores/attempts.jsonl`; challenger code is kept in `scores/attempts/code/`, results and equity curves in `scores/attempts/results/`.

**Setup**
- Secrets: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` (plus the Alpaca keys already there).
- Optional repository variables:
  - `IMPROVE_ROLES` e.g. `planner=google,coder=anthropic,adversary=openai` (coder and adversary must differ);
  - `IMPROVE_ROTATE=1` to rotate the three AIs through the three roles, one step per attempt;
  - `IMPROVE_TIER=cheap|mid|strong` to force a model tier; `IMPROVE_MODEL_ANTHROPIC` / `_OPENAI` / `_GOOGLE` to force one model ID;
  - `IMPROVE_PAUSED=true` to stop the loop (the chain stops after the current cycle), e.g. during the contest's trading week when code must not change.
- Offline dry run, scripted AIs, writes only to `data/cache/fake_improve/`:
  `python -m agent.improve.loop --fake --source synthetic --years 1`

## Daily loss guard (stay inside the contest's 5% rule)

**To be reviewed after the contest** (Kirsten, 2026-11-29: keep within the contest rules for now, and revisit once
the other fixes are in). Settings in `config.GuardLimits`, code in `agent/guard.py`:

- every 15 minutes while the market is open (`guard.yml`) and in every trading run, each account's loss on the day
  is checked against yesterday's close. At **-4%** every open position is closed, biggest losers first, and no new
  trades are opened until the next day;
- there is **no cap** on how much is at risk, so normal days trade exactly as before. A blanket 6% cap was tried and
  rejected because it cut profit on every day to fix a handful of bad ones (Kirsten chose "close at -4%, no cap");
- backtests close everything at the close on a day that ends 4% down (live, it happens sooner, every 15 minutes);
- research chart lines may turn the guard off (`config.research_without_guard()`, e.g. the "5% per trade, no
  brakes" lines), but must then be labelled "breaks the 5% daily rule, not for the contest" (Kirsten, 2026-11-29).

## Robustness checks

Shown in the dashboard's "Is it robust?" section. None of them uses AI.

- **Real prices vs the backtest** (`agent/fills.py`): every live option quote and fill is logged in `logs/fills.csv`
  next to the price the backtest would have assumed. Nightly, `scores/fills.json` says whether the backtest's
  option prices (`BACKTEST.iv_multiplier`) and slippage (`BACKTEST.slippage_pct`) are realistic and suggests new
  values once there are enough quotes and fills. Applying them is a manual step, because it moves every score.
- **Fragility numbers in the gate** (`agent/scoring.py`): Sharpe, Calmar, profit factor, average profit per trade
  and the longest time below a previous high. A new version must keep its profit factor above 1, its Sharpe no more
  than 0.3 below the champion's and its recovery time no more than 63 trading days longer.
- **Kill switch** (`agent/health.py`): before new trades, checks for stale prices, repeated failed runs, a model with
  no usable forecast, and the positions file disagreeing with Alpaca. Any problem blocks new trades for that run
  (exits keep running) and opens a GitHub issue. Add a file `state/PAUSE` to stop new trades by hand.
- **Drift** (`agent/drift.py`): each model's recent hit rate per stock, flagged when it falls below 40% or 15 points
  under its usual rate.
- **Stress tests** (`agent/stress.py`, `stress.yml`, Sundays): the champion with 2x slippage, 25% dearer options,
  a quarter of entries missed, and over 7 years with the 2020, 2022, 2024 and 2025 sell-offs.
- **Luck check** (`agent/montecarlo.py`): the champion's backtest trades replayed in 5,000 random orders, for the
  range of outcomes and the chance of a very large dip.

## Every new version is measured the same way (the version pack)

When a new version takes over (v9 onwards), the Improve workflow starts its **version pack** automatically
(`agent/version_pack.py`, step "Build the version pack for a new champion"). Nobody has to remember it. Each
run is started once; if one fails it is asked for again after 8 hours.

**Lines**, each built on the new version vN (ids from `agent/regimes.py`):

| Line | id |
|---|---|
| vN itself | vN |
| vN at 5% per trade, no brakes | risk5 |
| vN at 3% per trade, no brakes | risk3 |
| vN + earnings lottery tickets (0.75% each) | earn_075 |
| vN + QQQ call in very broad, calm rallies | index_qqq_70 |
| vN + QQQ call + 5-day pause after 2 stops | fix_streak_qqq70 |
| vN + breadth 60% rule | trend_cut60 |

**History lengths**: 3 years, 5 years (includes 2022) and 12 years (free yfinance history). Only the part from
January 2024 uses real option prices, and a line counts as real only when at least 90% of its trades since then (and
90% of its add-on's own trades) were real-priced (`version_pack.is_real`). The pack starts only after the new
champion's files are pushed, so it can find them.
Results: `scores/regimes_packvN_<3y|5y|12y>.json` and `versions_packvN_*.json`.

**Numbers for every line**: return, worst dip, Sharpe, Calmar, profit factor, longest stretch below an earlier
high (trading days), return on quiet days only (next to the S&P's on the same days), and the gate verdict
against vN itself.

**Where it shows**: the dashboard's "Every version measured the same way" table, the 5% and add-on lines on the
main chart (the 5% line for every version from v5 on), and the live forward-test tracks (`agent/shadow.py`
builds its add-ons on the current champion).

To add a new standard line, add its id to `PACK` in `agent/version_pack.py`; every later version gets it.
`python -m agent.version_pack status` shows what is missing for the current champion.

## Dashboard

`python -m agent.dashboard` writes `docs/index.html`, one self-contained page built from `scores/` and `logs/`. Every
workflow on `main` rebuilds and commits it (pull requests never include `docs/`). To publish: Settings → Pages →
Deploy from a branch → `main`, folder `/docs`.

From the top, it shows:
- **Money over time, real prices only** (PR #12): every line starts at $100,000 on 2 January 2024 and uses only the
  real-price period;
- **Solid lines are real, dotted lines are estimates** (PR #15), on this chart and the 3-year chart:
  - lines that ran on real option prices are **solid** and switched on to start with. A line counts as real only if
    at least 90% of its own trades since January 2024 used real prices (the same rule as the gate). The S&P and cash
    need no option prices, so they count as real;
  - lines that ran on estimated prices are **dotted**, folded away under "Ran on estimated prices" and hidden until
    you switch them on;
  - a strip along the top labels every 3-month block Jumpy, Smooth or Flat (the same labels as the block table
    below). Buttons switch single blocks on or off, with shortcuts "All blocks", "Jumpy only", "Smooth only" and
    "Flat only". The blocks left on are shown side by side, so you can see how each version does in one kind of
    market;
- **Three years**, then the **5-year** and **12-year** charts underneath, for information. Every line is labelled with
  its version, and with "(estimated prices)" or "(partly estimated prices: N% of trades real)" when fewer than 90% of
  its trades were real-priced (PR #13);
- **Every 3 months on its own** (PR #14, `agent/quarter_blocks.py`): the last 3 years cut into 3-month blocks, each with
  start amount, end amount, money won or lost, % and what the S&P did. Each block is labelled by what the S&P did, so
  it's the same for every version:
  - **jumpy:** the S&P's daily moves add up to 15% a year or more, or it fell 8% or more from a high inside the block;
  - **flat:** not jumpy, and the S&P ended within 3% of where it started;
  - **smooth:** everything else (a steady climb or slide).

  A totals table shows, for every version, the money made in flat, smooth and jumpy blocks;
- **Every version measured the same way** (the version pack table);
- **AI Judge scorecard** for account 2 (PR #9): money added by the panel and by each AI on the same trades, skips that
  dodged a loss, a confidence (Brier) score, the copy check, the decision-log check and the weekly lessons;
- **Is it robust?**, the **leaderboard**, **champion history**, **how the AIs are doing**, **every attempt**, live
  paper equity, live vs backtest, and AI spend against the $25 total.

## More detail

### Account 2 (AI Judge), calibration and skip reasons

- **Account 2 (account 1 + AI Judge panel):** a second free Alpaca paper account that is an exact clone of
  account 1 except for trade size, so the AI Judge is scored on its decisions alone (design agreed 28 Nov 2026).
  - *Trade plan:* account 1 writes every trade it places to `state/plans/YYYY-MM-DD.json` (contract, limit price,
    normal contract count, brake readings, code version) with a SHA-256 fingerprint (`agent/plan.py`). Account 2
    does not run the champion itself: it may only trade contracts on today's plan, at the plan's price, and refuses a plan
    that is missing, altered or made by other code. Exits follow the same rules on the same runs.
  - *Panel (`agent/judge.py`):* Gemini 4 Argon and GPT-6.2 Sol each read the briefing on their own (forecast,
    prices, option price and IV, events, Alpaca news with summaries, playbook, VIX mood, its own track record and
    lessons); Claude Sonnet 5.5 sees both answers as "Advisor A/B" and gives the final size (0 to 1.5). Code
    enforces the rules: size only; above 1 needs named evidence; both advisors at 0 = skip; the chair can't exceed
    the bigger advisor size; any AI failure or an empty budget = normal size 1.0; contest limits apply afterwards.
    Override models with repo variables `JUDGE_ADVISORS` / `JUDGE_CHAIR`.
  - *Ledger (`agent/ledger.py`):* every decision, with the exact briefing and raw replies, is appended to
    `logs/account2/ledger.jsonl`, each line holding the hash of the line before; `python -m agent.ledger --verify`.
  - *Nightly (`agent/judge_score.py`, $0):* outcomes at normal size from account 1's real fills, value added per AI
    (panel, each advisor) on the same trades, skips that dodged a loss, Brier score, and a clone check that
    account 2 differs only in contract counts; `scores/judge_report.json`.
  - *Fridays (`agent/judge_review.py`):* one chair call writes up to 5 lessons, each citing 3+ trades;
    `state/account2/judge_lessons.json`, history in `logs/account2/lessons_history.jsonl`.
  - *Budget:* the loop stops $5 short of the $25 (less what the Judges have spent), so the Judges keep their share
    (`IMPROVE.judge_reserve_usd`). Needs secrets `ALPACA_API_KEY_2` / `ALPACA_SECRET_KEY_2`. (`agent/runner_up.py`
    can pick the best non-champion version for a future account; not used now.)
- **Credit spread exits:** by default credit spreads take profit at 50% of the credit and stop once the loss reaches
  2x the credit (`credit_stop_multiple`). A strategy can change or turn off both.
- **Calibration:** `python -m agent.calibration` (run after the last trading run of each weekday) checks whether
  forecasts that claimed X% were right X% of the time; `scores/calibration.json`.
- **Skip reasons:** every forecast that did not become a trade is logged with its reason in `logs/skips.csv`.
- **Cycle reports and market groups:** `scores/cycle_reports/`, `scores/promising.json`, and the manual
  "Market groups" workflow (`python -m agent.groups`).
