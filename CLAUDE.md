# Project map (read this first)

An options trading agent on Alpaca **paper** accounts, entered in a contest. Python 3.12, run by GitHub Actions.
The owner, Kirsten, is a beginner: write every user-facing text in plain English.

- Aims and rules: `spec/app.md`. Where things stand: `spec/progress.md`. People-facing docs: `README.md`, `handbook/`.
- How the auto coding pipeline works: `handbook/pipeline.md`. Its settings and file rules: `models.yaml`.

## Layout

| Path | What it is |
| --- | --- |
| `agent/run_daily.py` | Daily live entry point (trades the champion). `agent/guard.py`: -4% daily close-all guard. `agent/health.py`: kill switch. |
| `agent/config.py`, `agent/risk.py` | Contest risk limits and the risk gate every trade passes. Protected. |
| `agent/scoring.py`, `agent/improve/` | Scoring and the self-improvement loop with its promotion gate. Protected. |
| `agent/real_options.py` | Real historical option prices and the "at least 90% of trades real" count. Protected. |
| `agent/model.py`, `agent/models/` | Forecast models. `agent/models/challengers/` holds promoted versions (protected). |
| `agent/strategy.py`, `agent/portfolio.py`, `agent/broker.py` | Forecast to trade idea, open positions, Alpaca paper wrapper. |
| `agent/backtest.py` | Walk-forward backtest. `--source synthetic` works offline. |
| `agent/regimes.py`, `agent/styles.py`, `agent/overlays.py`, `agent/structure_study.py`, `agent/version_pack.py` | Research studies (most are still imported by live code, so changing them is live-lane work). |
| `agent/dashboard.py` | Builds `docs/index.html` and `docs/data.json` (GitHub Pages). Generated on main only. |
| `research/` | Studies live trading never loads (`research/multi_start.py`: every version from 5 start dates; `research/market_types.py`: smooth, flat and jumpy quarters; `research/jumpy_switch.py`: pause new trades while a jumpy warning is on; `research/jumpy_losses.py`: which of the champion's trades win and lose, by quarter type, warning and call or put; `research/calm_size.py`: bigger bets only while no jumpy warning is on; `research/politician_signal.py`: follow Congress members' published trades; `research/attention_signal.py`: pause new trades after a Wikipedia page-view spike; `research/attention_neighbours.py`: the same rule at 1.5x and 2.5x, side by side with 2x and 3x; `research/attention_wide.py`: the 2x rule from all 21 start days and over the last 6 months; `research/attention_wide_15.py`: the same check at 1.5x, compared with the saved 2x result; `research/chips_wide.py`: the chips announcement rule from all 21 start days and over the last 6 months; `research/earnings_days.py`: pause a stock's new trades around its own earnings report; `research/stacked_signals.py`: the page-view, earnings and chips rules switched on together; `research/earnings_wide.py`: the earnings rule from all 21 start days and over the last 6 months; `research/policy_news.py`: tariff and chip announcements from the Federal Register, dated by publication; `research/policy_signal.py`: pause new trades for 2 days after a tariff or chips announcement; `research/trump_signal.py`: pause new trades around Trump tariff and chips posts; `research/trump_posts.py`: Trump's Truth Social posts on tariffs, chips and markets, with the first trading day each could be used; `research/best_by_type.py`: the best techniques for smooth, flat and jumpy quarters replayed from 5 start dates; `research/breadth_filter.py`: skip the champion's new calls on weak breadth and new puts on strong breadth; `research/kept_recheck.py`: re-run the four kept signal rules against today's champion, old verdict beside new; `research/signal_verdicts.py`: every signal test's verdict on one page; `research/attention_gate.py`: the page-view rule built into a candidate model and run through the official promotion check, promoting nothing; `research/put_call.py`: Cboe daily put/call ratio with public dates and spikes; `research/spending.py`: what the AI has cost each month against its limit; `research/idle_money.py`: how much of the time the champion's money is at work; `research/put_call_signal.py`: skip new calls or new puts for 2 trading days after a put/call spike; `research/world_markets.py`: whether an overnight move in Japan, Hong Kong or Europe predicts the US day or v14's trades, and what options on world funds cost; `research/bet_size.py`: the champion with bigger bets (3-5% per trade) from the 5 start dates; `research/europe_signal.py`: skip new calls after a big-up Europe opening and new puts after a big-down one; `research/chain_snapshot.py`: option bid/ask and implied volatility for our names at the US open, mid-day and close, saved encrypted by `.github/workflows/option-chains.yml`). Results from real-price runs go in `research/results/`. |
| `scores/` | Saved results. `scores/champion.json` says which version trades live (protected). |
| `state/`, `logs/` | Live trading state and logs, written by workflows (protected). |
| `data/vendor/` | Encrypted copy of market data we don't own. Plain copies are never committed. |
| `tests/` | pytest. Tests run offline (no network, no private data). |

## Rules

- Paper trading only. Never add real-money endpoints, never print or commit secrets.
- Never commit `docs/data.json`, `docs/index.html`, or plain vendor price data (`real_options/`, `wide_options/`,
  `structure_options/`, `option_surface/`, `databento_options/`, `option_chains/`).
- A result counts as "real" only with at least 90% of trades priced from real option prices (Jan 2024 onwards),
  and a new version must win from 3 of 5 start dates.
- Run the tests with `python -m pytest -q` (or one file: `python -m pytest -q tests/test_x.py`).
