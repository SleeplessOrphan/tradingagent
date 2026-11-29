#!/usr/bin/env bash
# Runs after the adversary's verdict on an agent branch.
#   approve         -> every required check green? research lane: merge and start the after-merge check;
#                      live lane (touches a file the live trading run loads): label it needs-kirsten and wait
#   request_changes -> next coder round with the review as feedback
#   escalate        -> stall: the spec or task needs a human decision
# Env: ISSUE, PR, BRANCH, VERDICT, REASON, JOB_RESULT
source "$(dirname "$0")/lib.sh"
pipeline_on || exit 0
n=${ISSUE:-} pr=${PR:?} branch=${BRANCH:?} verdict=${VERDICT:-}
run_url="$GITHUB_SERVER_URL/$GH_REPO/actions/runs/$GITHUB_RUN_ID"

# merge runs inside $(...), a subshell, so its error goes through a file to reach the stall message.
merge_error="" merge_log="$RUNNER_TEMP/merge-error.txt"
# GitHub sometimes refuses a merge for a few seconds after the statuses are posted or main moves ("base
# branch was modified", checks not registered yet), so try three times before giving up.
merge() {
  local sha try
  for try in 1 2 3; do
    sha=$(gh pr view "$pr" --json headRefOid -q .headRefOid)
    if gh pr merge "$pr" --squash --delete-branch --match-head-commit "$sha" >"$merge_log" 2>&1; then break; fi
    # If squash merging is switched off in the repo settings, use a merge commit instead.
    if grep -qi 'squash' "$merge_log" && gh pr merge "$pr" --merge --delete-branch --match-head-commit "$sha" >"$merge_log" 2>&1; then break; fi
    cat "$merge_log" >&2
    if grep -qiE 'conflict|not mergeable' "$merge_log" || (( try == 3 )); then return 1; fi
    sleep 20
  done
  sleep 5
  gh pr view "$pr" --json mergeCommit -q .mergeCommit.oid
}

# If main moved on while this task ran (for example your own PR merged), the PR can conflict with main.
# Merge main into the task branch (CHANGELOG.md lines from both sides are kept, see .gitattributes) and
# send it round CI and review again. Up to 3 times per attempt (main moves often: every merged PR adds a
# CHANGELOG line, and GitHub's own merge ignores the union rule), and only when git can merge cleanly.
catch_up_with_main() {
  local state
  state=$(gh api "repos/$GH_REPO/pulls/$pr" --jq .mergeable_state)
  # GitHub works the state out lazily, so the first answer can be "unknown".
  if [[ $state == unknown ]]; then sleep 10; state=$(gh api "repos/$GH_REPO/pulls/$pr" --jq .mergeable_state); fi
  [[ $state =~ ^(dirty|behind)$ ]] || return 1
  (( $(markers "$n" caught-up | wc -l) < 3 )) || return 1
  git_push_setup "pipeline-bot"
  git fetch -q origin main "$branch"
  git checkout -q -B catch-up "origin/$branch"
  if ! git merge -q --no-edit origin/main; then
    git merge --abort || true
    merge_error="it conflicts with main in a way git can't resolve on its own"
    return 1
  fi
  git push -q origin "HEAD:$branch"
}

# The reviewer crashed before starting (see agent.sh review): run the review again on the same commit.
if [[ $verdict == retry ]]; then
  dispatch pipeline-adversary-review.yml "$branch" "$n" "issue=$n" "pr=$pr"
  exit 0
fi

# Report the verdict as a commit status on the commit the adversary reviewed (see report_status in lib.sh).
if [[ -n $verdict ]]; then
  [[ $verdict == approve ]] && st=success || st=failure
  report_status "${SHA:-$GITHUB_SHA}" adversary-verdict "$st" "$verdict"
  sleep 3
fi

if [[ $branch == revert/* ]]; then
  if [[ $verdict == approve ]] && sha=$(merge); then
    alert "↩️ Reverted: PR #$pr undid a change that failed the after-merge check (task #$n). Checking main again."
    dispatch pipeline-aftermerge.yml main "" "sha=$sha" "issue=$n" "mode=revert"
  else
    alert "The automatic revert PR #$pr could not be merged. Main may be broken; please look. [Run]($run_url)"
  fi
  exit 0
fi

if [[ -z $verdict ]]; then
  # The review was skipped (task stalled or over budget) or crashed before writing a verdict.
  if labels_of "$n" | grep -qx stalled; then exit 0; fi
  stall "$n" "the adversary review did not finish (job result: ${JOB_RESULT:-unknown}). [Run]($run_url)"
  exit 0
fi

# The lane: does the change touch a file the live trading run loads (or requirements.txt)?
lane_files() {
  git fetch -q origin main "$branch"
  git diff --name-only "$(git merge-base origin/main "origin/$branch")" "origin/$branch" | grep -xFf <(live_files) || true
}

case $verdict in
  approve)
    head_sha=$(gh pr view "$pr" --json headRefOid -q .headRefOid)
    missing=$(missing_checks "$head_sha")
    if [[ -n $missing ]]; then
      stall "$n" "the adversary approved #$pr but these required checks are not green on ${head_sha:0:7}: $(tr '\n' ' ' <<<"$missing"). [Run]($run_url)"
      exit 0
    fi
    live=$(lane_files)
    if [[ -n $live ]] && live_merge_auto; then
      add_labels "$n" lane:live
      comment "$n" "This change touches live-trading files, and live changes merge on their own right now (models.yaml live_merge):
$(sed 's/^/- \`/; s/$/\`/' <<<"$live")"
      alert "Task #$n changes live-trading files and is merging on its own (live_merge setting): #$pr."
      live=""
    fi
    if [[ -n $live ]]; then
      add_labels "$pr" needs-kirsten lane:live
      add_labels "$n" lane:live
      comment "$pr" "**This change waits for Kirsten.** Every check is green and the adversary approved it, but it changes files the live trading run loads:

$(sed 's/^/- \`/; s/$/\`/' <<<"$live")

Kirsten: read the plain-English summary in the task, then click **Merge pull request** to accept it (the after-merge check then runs on main), or **Close pull request** to drop it. Nothing else starts until you decide."
      comment "$n" "⏳ #$pr is approved and waits for Kirsten's merge (live lane). <!-- awaiting-kirsten:$head_sha -->"
      set_stage "$n" kirsten
      alert "Task #$n is ready but changes live-trading files, so it waits for you: #$pr. Merge it to accept, or close it to drop it."
      exit 0
    fi
    labels_of "$n" | grep -qx lane:live || add_labels "$n" lane:research
    if sha=$(merge); then
      comment "$n" "🔀 Merged #$pr as ${sha:0:7} (research lane). Next: the after-merge check on main.
<!-- merged:$sha -->"
      set_stage "$n" aftermerge
      dispatch pipeline-aftermerge.yml main "$n" "sha=$sha" "issue=$n" "mode=task"
    elif merge_error=$(head -1 "$merge_log" 2>/dev/null); catch_up_with_main; then
      comment "$n" "🔄 Main moved while #$pr was in progress. Merged main into \`$branch\`; CI and review run again on the result.
<!-- caught-up:1 -->"
      set_stage "$n" ci
      dispatch pipeline-ci.yml "$branch" "$n" "issue=$n"
    else
      stall "$n" "the adversary approved #$pr but GitHub refused the merge: ${merge_error:-unknown reason}. [Run]($run_url)"
    fi
    ;;
  escalate)
    stall "$n" "the adversary escalated #$pr for a human decision: ${REASON:-see the PR}"
    ;;
  *)
    r=$(last_round "$n"); r=${r:-1}
    set_stage "$n" code
    dispatch pipeline-coder.yml main "$n" "issue=$n" "round=$((r + 1))"
    ;;
esac
