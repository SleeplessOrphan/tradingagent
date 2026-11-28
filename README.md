# Trading Agent

An AI agent that trades **options** on an **Alpaca paper account**, on its own, every trading day.
It runs on GitHub Actions, so nothing needs to stay switched on.

> Paper trading only. The broker layer refuses to start unless `ALPACA_PAPER=true` and the endpoint is Alpaca's paper API.

## How it decides

1. **Data** (`agent/data.py`): daily prices for SPY, QQQ, AAPL, MSFT, NVDA from Alpaca (free IEX feed), with Yahoo Finance as a fallback.
2. **Forecast**: predicts whether each stock is higher in 5 trading days, as P(up) plus a confidence score. All models use the same simple signals (1/5/20-day returns, gaps to the 10/50-day averages, 20-day volatility, vol ratio, RSI). There are three, and the backtest picks which one trades:

   | Key | Model | File | Retrained |
   |---|---|---|---|
   | `logreg` | Logistic regression (baseline) | `agent/model.py` | every run |
   | `lightgbm` | LightGBM gradient-boosted trees, small and heavily regularised | `agent/models/lgbm.py` | every run |
   | `tft` | Temporal Fusion Transformer (compact, CPU), looking at the last 30 days per ticker | `agent/models/tft.py` | weekly, cached in `state/tft_model.pt` |

   To give the data-hungry models enough examples, every model **learns** from 23 tickers (`TRAIN_UNIVERSE` in `agent/config.py`: the watchlist plus index/sector ETFs and large caps) over 7 years, but the agent only **trades** the 5 watchlist symbols.
3. **Strategy** (`agent/strategy.py`): P(up) ≥ 0.58 buys a **call debit spread** (long near-the-money call, short call ~5% higher). P(up) ≤ 0.42 buys a **put debit spread**. Anything in between: no trade. Expiry is the listed date closest to 21 days out.
4. **Risk gate** (`agent/risk.py`), with limits frozen in `agent/config.py`:
   - at most **2%** of equity at risk per trade (a debit spread can only lose what it cost, so size = ⌊2% × equity ÷ (debit × 100)⌋)
   - at most **5** open spreads, one per symbol
   - **no new trades** once the account is down **3%** on the day
   - spreads are **closed** after 5 trading days or with ≤ 2 days to expiry, whichever comes first
   - spreads costing more than 75% of their width are skipped (poor payoff)
5. **Orders** (`agent/broker.py`): both legs go in as one multi-leg order (limit near mid to open, market to close).
6. **Log** (`agent/log.py`): every forecast, order, fill, exit, balance and error is appended to `logs/*.csv`, and open spreads are kept in `state/positions.json`. The workflow commits both back to the repo after each run.

## Backtest

`agent/backtest.py` replays the last 3 years walk-forward:
- the model is refit every 21 trading days using only rows whose 5-day outcome was already known (no look-ahead; covered by tests);
- a forecast from day *d*'s close is traded at day *d+1*'s open;
- option prices are **estimated** with Black-Scholes from trailing 20-day volatility × 1.15, plus 3% slippage each way, because free historical option prices aren't available;
- the same risk gate as live trading is applied.

By default it backtests all three models on the same data (`--models logreg,lightgbm,tft`) and writes `scores/comparison.json`. The champion is the model with the best score on the locked test period (score = total return − 0.5 × |max drawdown|; ties go to the lower drawdown, as in the contest rules). `--save-champion` writes it to `scores/champion.json`, and the daily run trades whichever model that file names (logistic regression until a champion exists).

TFT is retrained every 63 trading days in the backtest instead of 21, which keeps the full comparison to roughly 10–15 minutes on a standard 4-CPU GitHub runner.

It reports accuracy, accuracy on traded signals, total return, CAGR, max drawdown, Sharpe, trade count and win rate, for the full period and for the **locked test period** (last 126 trading days, reserved for Phase 2's champion/challenger gate).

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
  config.py     watchlist, frozen risk limits, strategy and backtest settings (protected)
  data.py       price loading (Alpaca, Yahoo, synthetic) with a local cache
  model.py      features, labels and the baseline logistic regression
  models/       model registry, LightGBM and TFT, champion lookup and TFT caching
  strategy.py   forecast -> call/put debit spread idea
  risk.py       risk gate and exit rules (protected)
  pricing.py    Black-Scholes for the backtest
  broker.py     Alpaca paper wrapper (option chains, quotes, multi-leg orders)
  portfolio.py  open spreads in state/positions.json
  backtest.py   walk-forward backtest
  scoring.py    metrics, score and champion files (protected)
  log.py        CSV logs in logs/
  run_daily.py  the daily entry point
  improve/      Phase 2 loop: roles and vendors, AI clients, prompts, guards, evaluation, history (protected)
  models/challengers/   challengers promoted by the loop
  dashboard.py  builds docs/index.html
tests/          offline tests (no keys, no network)
logs/ state/ scores/ docs/   written by the agent and committed by the workflows
```

## Phase 2: self-improvement loop

Improvement cycles run **back to back** (`.github/workflows/improve.yml`: each run starts the next) until the AI budget is used, then stop. An hourly schedule only restarts the chain if it breaks; runs never overlap and use a separate queue from trading. Each cycle:

1. **Planner** (Google `gemini-3.8-flash`) reads pre-lock scores, the live log summary and every past attempt (locked-period results are hidden from it) and proposes **up to 3 ideas**, cost-cutting first: trade only on high confidence, stand aside in weak regimes, fewer and better trades.
2. **Coder** (Anthropic `claude-haiku-5-5`) writes **3 variants** of each idea: one file each, defining `class Challenger` with the usual `fit` / `predict_proba` / `forecast` interface.
3. **Automatic checks** on every variant (no AI involved, `agent/improve/guards.py`):
   - static check: only numpy/pandas/sklearn/lightgbm/torch/scipy and `agent.model` may be imported; no file, network or process access, no `eval`/`exec`/`open`;
   - each runs in a **separate process with no API keys** and a time limit;
   - **determinism**: two fits must agree;
   - **look-ahead**: predictions up to a date must not move when every later label is flipped and every later feature scrambled;
   - **protected files**: everything listed in `.github/CODEOWNERS` is hashed before and after; any change aborts (and the workflow refuses to commit).
   If no variant of an idea passes, the coder gets one repair round.
4. Every surviving variant is **backtested** against the champion on the same data. The single best candidate of the whole cycle, chosen by its score **before** the locked period, goes forward; the locked period is looked at once per cycle.
5. **Adversary** (OpenAI `gpt-6-luna`) sees the idea, the code and the results and tries to break it (look-ahead, overfitting, protected changes). It must approve.
6. **Gate** (`scoring.gate`, protected). On the locked test period the challenger must beat the champion's score by **0.005**, have **no bigger drawdown**, win in at least **2 of the 3 thirds** of the locked period, and not be more than 0.02 worse **before** the lock.
7. A winner is saved to `agent/models/challengers/<key>.py` and **immediately becomes the champion**, so every later cycle has to beat the best model so far. The model that **trades** follows the champion up to 4 times a day (`state/live_model.json`).

Every attempt, including failures, is appended to `scores/attempts.jsonl`; challenger code is kept in `scores/attempts/code/`, results and equity curves in `scores/attempts/results/`.

**Limits** (in `agent/config.py`, protected): AI budget **$25 in total** (`total_ai_budget_usd`, checked before every AI call; spend is tracked in `scores/ai_spend.json` using the per-token prices in `agent/improve/settings.py`). When it is used the loop stops and does not restart next month until the number is raised. Also: gate margin, thirds rule, pre-lock tolerance, live switches per day.

**Setup**
- Secrets: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` (plus the Alpaca keys already there).
- Optional repository variables:
  - `IMPROVE_ROLES` e.g. `planner=google,coder=anthropic,adversary=openai` (coder and adversary must differ);
  - `IMPROVE_ROTATE=1` to rotate the three AIs through the three roles, one step per attempt;
  - `IMPROVE_MODEL_ANTHROPIC` / `_OPENAI` / `_GOOGLE` to change model IDs (defaults `claude-haiku-5-5`, `gpt-6-luna`, `gemini-3.8-flash`: the cheapest current models; the flagships cost 10 to 40 times more per cycle);
  - `IMPROVE_PAUSED=true` to stop the loop (the chain stops after the current cycle), e.g. during the contest's trading week when code must not change.
- Offline dry run, scripted AIs, writes only to `data/cache/fake_improve/`:
  `python -m agent.improve.loop --fake --source synthetic --years 1`

## Dashboard

`python -m agent.dashboard` writes `docs/index.html`, one self-contained page built from `scores/` and `logs/`. Every workflow rebuilds and commits it. To publish: Settings → Pages → Deploy from a branch → `main`, folder `/docs`.

It shows:
- **Leaderboard** of every model and challenger, ranked by locked-period score, with return, max drawdown, Sharpe, win rate, trade count, accuracy, pre-lock score and full-period return (sortable);
- **Backtest equity curves** with the locked period shaded;
- **Champion history**: each version, when it went live, what changed and its locked-period result;
- **How the AIs are doing**: idea funnel (proposed → built → approved → passed gate → promoted), and per role and vendor: ideas and promotions (planner), builds passing checks and look-ahead caught (coder), rejections and vetoes (adversary), calls, tokens and cost;
- **Every attempt** with outcome and reason;
- **Live paper equity** versus the champion's backtest, and AI spend against the monthly cap.

## Done when (Phase 1)
- [ ] Trades on its own for 3 days without errors (`logs/events.csv` has no `error` rows)
- [ ] Backtest produces a score
- [ ] Score saved as `scores/champion_v1.json`
