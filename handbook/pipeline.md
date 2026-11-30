# The auto coding pipeline

The pipeline does the project's coding in small steps, on GitHub Actions, while you're away. It is the same
pipeline as `SleeplessOrphan/testauto`, adapted for the trading agent. You write the aims (`spec/app.md`),
it plans small tasks, writes and checks them, and tells you on the **System alerts** issue when something
needs you. `spec/progress.md` shows where things stand against each aim.
Not sure what a word means? Look it up in the [glossary](glossary.md).

It is switched off until the repository variable `PIPELINE_ON` is `true`, and it only ever runs in
`SleeplessOrphan/tradingagent`. The contest fork never runs it.

## What happens to one task

Each task is a GitHub issue. Its labels show where it is.

| Stage | Workflow | What happens |
| --- | --- | --- |
| plan | `pipeline-planner` | When `spec/app.md` says `status: ready` and fewer than 8 tasks are open, the planner (Opus) reads the spec and `spec/progress.md` and tops the queue up to **12** small tasks, labelled `queued` and `aim:A1` to `aim:A6`. It checks again after every finished task. |
| pick | `pipeline-dispatcher` | Takes the oldest `queued` task, but only if nothing else is running, nothing is stalled and nothing waits for you. One task at a time, strictly in order. |
| `stage:tests` | `pipeline-adversary-tests` | The adversary (Sonnet) writes failing tests from the acceptance criteria, before any code exists. It can only add new test files. |
| `stage:code` | `pipeline-coder` | The coder (Sonnet) makes the tests pass, explains the change in `CHANGELOG.md` and `handbook/`, writes one sentence for you, and opens the pull request. |
| `stage:ci` | `pipeline-ci` | The referee: `unit` (all tests), `smoke` (a short offline backtest), `docs-check`, `size-check`, `protected-files`, `no-generated`, `vendor-data`. Red goes back to the coder. |
| `stage:review` | `pipeline-adversary-review` | The adversary attacks the change: look-ahead, "real" results that aren't, live-trading risk, test gaming. Its verdict is the `adversary-verdict` check. |
| `stage:kirsten` | (you) | Only for **live-lane** changes: see below. |
| `stage:aftermerge` | `pipeline-aftermerge` | On the merged commit, the tests and the offline backtest run again. Pass closes the task and updates `spec/progress.md`. Fail opens a revert PR that undoes the change by itself. |

If the task built a study that needs real option prices, `pipeline-research-run` then runs it on the saved
real prices and saves the results in `research/results/`. Agent jobs never see the private price data, the
Alpaca keys or the data key.

## The two lanes

- **Research lane:** the change touches nothing the live trading run loads. Once every check is green and
  the adversary approves, the pipeline merges it.
- **Live lane:** the change touches a file that the daily trading run, the loss guard or the health check
  loads, or `requirements.txt`. The pipeline gets it fully checked and approved, labels the PR
  `needs-kirsten`, and mentions you on the alerts issue. **Merge** it to accept it (the after-merge check
  then runs), or **Close** it to drop it. Nothing else starts until you decide.

The lane comes from the files actually changed, worked out from the imports in the code each time, plus
`scores/champion.json` and `state/live_model.json` (they choose what trades).

Whether live changes wait for you is one setting, `live_merge` in `models.yaml`: `kirsten` (wait for your
click), `auto` (merge themselves), or `practice` (merge themselves until `live_merge_auto_until`, then wait).

## PRs from the project threads merge themselves too

`pipeline-automerge` merges a PR opened by one of your project threads once every check on it is green and it
merges cleanly, so you don't have to click. It skips drafts, PRs from other people or forks, and PRs labelled
`hold`, `do-not-merge` or `needs-kirsten`. A PR that changes live trading follows `live_merge`. Each merge
is recorded on the alerts issue (without emailing you). To stop one PR merging, add the label `hold`.

## The guardrails

| Rule | How it's enforced |
| --- | --- |
| Agents can't change the rules | `protected-files` fails if a task touches the champion, risk limits, the -4% guard, the gate and scoring, the real-price rules, the pipeline, the spec, data, logs or the dashboard. Those changes are also thrown away before committing. |
| Existing tests stay | A task may add tests but never edit or delete one that's already on main. The coder can't touch tests at all; `protected-files` compares them with the adversary's lock. |
| Small steps | `size-check` fails a task over 300 changed lines or 10 files (tests, `handbook/`, `CHANGELOG.md` and `CLAUDE.md` don't count toward files). The task stalls so it can be split. |
| Plain English | `docs-check` fails if code changed without `handbook/`, `README.md` or `CHANGELOG.md`. |
| No dashboard files in PRs | `no-generated` fails any branch that changes `docs/data.json` or `docs/index.html`. |
| No plain vendor data | `vendor-data` fails any branch that commits Alpaca or Databento prices outside the encrypted `data/vendor/`. |
| The merge gate | There is no branch ruleset (the trading and loop workflows push straight to main). Instead the pipeline refuses to merge unless every check in `models.yaml` `required_checks` is a green commit status on the PR's last commit. |
| Spend | A task stalls once it has spent **$1.50**. No new task or plan starts once the month's recorded spend reaches **$10**; a "Paused: monthly AI budget reached" issue opens, and closing it means "carry on anyway this month". It lifts itself when the next month starts. Your Anthropic Console limit is the hard backstop. |
| Test disputes | If the coder says a test is wrong, the adversary re-checks it once. Its ruling stands (fixed or kept), and the task carries on without waiting for you. |
| Retries | At most 3 coder rounds: 2 on Sonnet, then 1 on Opus, then stall so the project thread finds out why (you are told about every stall). The same failure twice in a row skips straight to Opus. |
| Stops are flagged | The watchdog runs hourly. It stalls a task whose workflow failed or that sat too long in one stage, and posts the last log lines. |

## Controls

- **Start it:** set `status: ready` at the top of `spec/app.md` (in your own PR), and set the repo variable
  `PIPELINE_ON` to `true`.
- **Pause everything:** open an issue (any title, e.g. "Pause") and add the label `pause`. Running steps
  finish, then wait. Close the issue to carry on.
- **Switch it off completely:** set `PIPELINE_ON` to `false`.
- **Retry a stalled task:** remove `stalled` and add `queued`. It picks up where it stopped. To start over
  on a fresh branch, also add `restart`.
- **Add a task by hand:** open an issue with acceptance criteria and add the label `task`. Add an
  `aim:A1`-style label so it shows on the progress page.
- **Change a model, a limit or a protected path:** edit `models.yaml` in your own PR.

A stalled task blocks the queue on purpose, so later tasks never build on unfinished work.

## Saving money

- `CLAUDE.md` is a one-page map every agent reads first instead of searching the repo.
- Saved plans: each plan is kept on the closed **Planner output** issue, so a failed planner run is finished
  for free, and the same top-up is never planned twice.
- An approval is reused when the same change comes back for review.
- A CI failure in a setup step (installing packages) reruns CI once for free.
- Sonnet runs at medium effort. Opus is used only for planning and the one escalation round.
