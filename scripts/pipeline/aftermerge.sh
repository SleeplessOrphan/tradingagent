#!/usr/bin/env bash
# After a task merges (this replaces testauto's Vercel staging step): on the merged commit, run the full test
# suite and a short offline backtest. Pass closes the task, starts its real-price study if it has one, and
# updates spec/progress.md. Fail opens a revert PR that is checked and merged automatically.
# Runs in the workspace checked out at $SHA, with the pipeline kit from main in $KIT.
# Env: SHA, ISSUE (may be empty), MODE (task|revert)
source "$(dirname "$0")/lib.sh"
pipeline_on || exit 0
sha=${SHA:?} n=${ISSUE:-} mode=${MODE:-task}
run_url="$GITHUB_SERVER_URL/$GH_REPO/actions/runs/$GITHUB_RUN_ID"

fail() { # reason [log]
  if [[ $mode == revert ]]; then
    alert "Main still fails the after-merge check after the automatic revert of task #$n: $1. Main needs a person. [Run]($run_url)"
    exit 1
  fi
  # Open a revert PR. CI and a mechanical check run on it, then it merges and main is checked again.
  local short=${sha:0:7} pr_url
  git_push_setup "pipeline-bot"
  git fetch -q origin main
  git checkout -q -B "revert/$short" origin/main
  # Tells the dispatcher a retry of this task must start again rather than just re-check main.
  comment "$n" "↩️ Reverting ${short} because it failed the after-merge check. <!-- reverted:$sha -->"
  local parent=()
  if git rev-parse -q --verify "$sha^2" >/dev/null; then parent=(-m 1); fi   # a merge commit (Kirsten merged it)
  if ! git revert --no-edit "${parent[@]}" "$sha"; then
    stall "$n" "failed the after-merge check ($1) and the automatic revert of ${short} hit a conflict. Please revert it by hand." "${2:-}"
    exit 1
  fi
  git push -q -f origin "revert/$short"
  pr_url=$(gh pr create --base main --head "revert/$short" \
    --title "Revert task #$n (${short}): failed the after-merge check" \
    --body "Automatic revert: $1. [Run]($run_url)
<!-- revert-of:$sha -->")
  stall "$n" "merged as ${short} but failed the after-merge check ($1). Revert PR #${pr_url##*/} is on its way in." "${2:-}"
  gh workflow run pipeline-ci.yml --ref main -f "branch=revert/$short" -f "issue=$n"
  exit 1
}

check() { # name command...
  local name=$1; shift
  echo "::group::$name"
  if "$@" > "$RUNNER_TEMP/check.log" 2>&1; then cat "$RUNNER_TEMP/check.log"; echo "::endgroup::"; return 0; fi
  cat "$RUNNER_TEMP/check.log"; echo "::endgroup::"
  return 1
}
# A failure here reverts the task and pays to build it again, so give a flaky run one more chance first.
for c in "tests|python -m pytest -q" "offline backtest|python -m agent.backtest --models logreg --source synthetic --years 1"; do
  name=${c%%|*} cmd=${c#*|}
  if ! check "$name" bash -c "$cmd"; then
    echo "$name failed; trying once more in 30 seconds."; sleep 30
    if ! check "$name" bash -c "$cmd"; then
      fail "the $name failed on main at ${sha:0:7}" "$(tail -40 "$RUNNER_TEMP/check.log" | sed 's/```/` ` `/g')"
    fi
  fi
done

if [[ $mode == revert ]]; then
  alert "Main passes the after-merge check again after the revert. Task #$n stays stalled until you re-queue it."
  dispatch pipeline-dispatcher.yml main ""
  exit 0
fi
if [[ -n $n ]]; then
  remove_labels "$n" in-progress stalled "stage:aftermerge"
  add_labels "$n" done
  study=$(gh issue view "$n" --json body -q .body | grep -oP '<!-- run:\K[a-z0-9_.]+(?= -->)' | head -1 || true)
  note=""
  if [[ -n $study ]]; then
    note=" Its real-price study (\`python -m $study\`) is starting in the research-run workflow; results land in research/results/."
    gh workflow run pipeline-research-run.yml --ref main -f "module=$study" -f "issue=$n" || note=" Its study could not be started; run research-run by hand."
  fi
  gh issue close "$n" --comment "🚀 Merged and checked on main (tests and an offline backtest passed). Task done. Total spend: \$$(task_cost "$n").$note" >/dev/null
  left=$(for l in queued in-progress stalled; do gh issue list --label "$l" --state open --json number -q '.[].number'; done)
  if [[ -z $left ]]; then
    alert "🎉 Task #$n was the last one in this wave. The planner now reads spec/progress.md and plans the next wave. This month's pipeline AI spend so far: \$$(month_spend)."
  fi
fi
bash "$KIT/scripts/pipeline/progress.sh" || echo "::warning::could not update spec/progress.md"
# Top the queue up if it is running low (the planner does nothing, at no cost, while enough tasks are open).
dispatch pipeline-planner.yml main ""
dispatch pipeline-dispatcher.yml main ""
