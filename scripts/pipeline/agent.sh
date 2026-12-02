#!/usr/bin/env bash
# Runs before and after each agent step.
#   agent.sh <tests|code|review> prepare
#   agent.sh <tests|code|review> finish <execution-file>
# Inputs come from the environment: ISSUE, ROUND (code), PR (review).
# prepare writes .pipeline/ (the agent's context) and sets step outputs skip, model, max_turns.
# finish keeps only the files that agent may change, commits, records cost and starts the next stage.
source "$(dirname "$0")/lib.sh"
role=$1 phase=$2 exec_file=${3:-}
n=${ISSUE:?ISSUE must be set}
mkdir -p .pipeline
run_url="$GITHUB_SERVER_URL/$GH_REPO/actions/runs/$GITHUB_RUN_ID"

out() { echo "$1" >> "$GITHUB_OUTPUT"; }
skip() { out "skip=true"; exit 0; }

role_key() { case $1 in tests) echo adversary_tests ;; review) echo adversary_review ;; code) echo coder ;; esac; }

write_task() {
  gh issue view "$n" --json number,title,body -q '"# Task #\(.number): \(.title)\n\n\(.body)"' > .pipeline/task.md
}

# File contents that are safe to paste into a comment.
clip() { sed 's/```/` ` `/g' "$1" | head -c 6000; }

if [[ $phase == prepare ]]; then
  if ! pipeline_on; then log "pipeline is off here"; skip; fi
  if labels_of "$n" | grep -qx stalled; then log "task is stalled"; skip; fi
  if over_budget "$n"; then
    stall "$n" "spent \$$(spend_since_resume "$n") of the \$$(cfg .limits.per_task_usd) per-task budget"
    skip
  fi
  write_task
  key=$(role_key "$role")
  case $role in
    tests)
      cp "$KIT/prompts/adversary-tests.md" .pipeline/instructions.md
      # A dispute: the coder says a test is wrong. Give the adversary the coder's notes and the CI feedback.
      if (( $(markers "$n" dispute | wc -l) > $(markers "$n" dispute-answered | wc -l) )); then
        { last_body_with "$n" "<!-- dispute:"; echo; last_body_with "$n" "<!-- feedback -->"; } > .pipeline/dispute.md
      fi
      ;;
    code)
      r=${ROUND:-1}
      max=$(cfg .limits.max_rounds)
      b=$(resume_base "$n")
      if (( r - b > max + 1 )); then
        stall "$n" "$((max + 1)) coder rounds without passing, so it stopped instead of spending more. The project thread will look at why and fix it"
        skip
      elif (( r - b == max + 1 )); then
        key=coder_escalation
      fi
      cp "$KIT/prompts/coder.md" .pipeline/instructions.md
      fb=$(last_body_with "$n" "<!-- feedback -->")
      if [[ -n $fb ]]; then printf '%s\n' "$fb" > .pipeline/feedback.md; fi
      ;;
    review)
      cp "$KIT/prompts/adversary-review.md" .pipeline/instructions.md
      git fetch -q origin main
      git diff "$(git merge-base origin/main HEAD)" HEAD > .pipeline/diff.patch
      change_hash > .pipeline/change-hash
      # Which lane this change is in, so the reviewer knows whether live trading loads the changed files.
      git diff --name-only "$(git merge-base origin/main HEAD)" HEAD | grep -xFf <(live_files) > .pipeline/live-files.txt || true
      # Don't pay for a second review of changes the adversary already approved (for example after
      # main was merged into the branch, or when a stalled task is resumed).
      reuse=""
      if all_markers "$n" approved-changes | grep -qx "$(cat .pipeline/change-hash)"; then
        reuse="the task's changes are identical to ones it already approved"
      else
        # Approvals recorded before change fingerprints existed: accept one made after the latest commit.
        head_time=$(git log -1 --format=%cI HEAD)
        approved_at=$(gh api "repos/$GH_REPO/issues/$n/comments" --paginate \
          --jq ".[] | select(.user.login==\"$BOT\" and (.body | test(\"^🔍 Review of #${PR:-x}: .approve.\"))) | .created_at" | tail -1)
        if [[ -n $approved_at ]] && (( $(date -d "$approved_at" +%s) > $(date -d "$head_time" +%s) )); then
          reuse="it approved this exact commit at $approved_at"
        fi
      fi
      if [[ -n $reuse ]]; then
        jq -n --arg s "Reused the adversary's earlier approval: $reuse. No new review was run." \
          '{verdict: "approve", summary: $s, findings: []}' > .pipeline/verdict.json
        out "reuse=true"
      fi
      ;;
  esac
  out "skip=false"
  out "role_key=$key"
  out "model=$(cfg ".roles.$key.model")"
  out "max_turns=$(cfg ".roles.$key.max_turns")"
  # Passed straight into claude_args, so it is empty when the role sets no effort.
  effort=$(cfg ".roles.$key.effort // \"\"")
  out "effort_arg=${effort:+--effort $effort}"
  exit 0
fi

# ---- finish ----
cost=$(run_cost "$exec_file")
model=${MODEL:-$(cfg ".roles.$(role_key "$role").model")}
git_push_setup "$role-bot"
branch=$(git rev-parse --abbrev-ref HEAD)
# The coder may change anything except protected files, tests, plain vendor data and the generated dashboard.
PROTECTED="$PROTECTED_RE|^tests/|^\.pipeline/|$VENDOR_RE|$GENERATED_RE"
# The adversary may only add this task's own test files (and small saved samples for them), never edit others.
TESTS_ALLOW="^tests/(test_issue_${n}_[A-Za-z0-9_]+\.py|fixtures/issue_${n}/[^ ]+)$"

case $role in
  tests)
    keep_only "$TESTS_ALLOW" "$VENDOR_RE"
    questions="None."
    if [[ -f .pipeline/questions.md ]]; then questions=$(clip .pipeline/questions.md); fi
    if [[ -f .pipeline/dispute.md ]] && git diff --cached --quiet; then
      comment "$n" "⚖️ The adversary kept its tests unchanged:

$questions
<!-- cost:$cost --> <!-- dispute-answered -->"
      # The adversary has ruled that its tests stand. That settles it: no person is needed. If the coder
      # already has a pull request, CI runs again and the reviewer decides; otherwise the coder gets
      # another round with the ruling as feedback. A coder may dispute only once, so this can't loop.
      pr=$(pr_for_branch "$branch")
      if [[ -n $pr ]]; then
        set_stage "$n" ci
        dispatch pipeline-ci.yml "$branch" "$n" "issue=$n"
      else
        comment "$n" "**Feedback for the coder:** the adversary checked the disputed tests and kept them. Make the code pass them as they are.
<!-- feedback -->"
        r=$(last_round "$n"); r=${r:-1}
        set_stage "$n" code
        dispatch pipeline-coder.yml main "$n" "issue=$n" "round=$((r + 1))"
      fi
      exit 0
    fi
    if git diff --cached --quiet; then
      err=$(run_error "$exec_file" || true); [[ -n $err ]] && err=" The AI run ended with an error: \`$err\`"
      comment "$n" "Adversary run wrote no tests.$err <!-- cost:$cost -->"
      stall "$n" "the adversary did not write any tests"
      exit 0
    fi
    # The tests must at least be valid Python. Otherwise the coder could never get them to pass.
    syntax_errors=$(for f in $(git diff --cached --name-only -- 'tests/*.py'); do python3 -m py_compile "$f" 2>&1; done || true)
    if [[ -n $syntax_errors ]]; then
      comment "$n" "Adversary's tests are not valid Python. <!-- cost:$cost -->
\`\`\`
$(head -c 3000 <<<"$syntax_errors")
\`\`\`"
      stall "$n" "the adversary's tests are not valid Python (see the comment above)"
      exit 0
    fi
    if [[ -f .pipeline/dispute.md ]]; then
      git commit -q -m "test: corrected tests for #$n after the coder's dispute (adversary)"
      git push -q origin "HEAD:$branch"
      r=$(last_round "$n"); r=${r:-1}
      comment "$n" "⚖️ **The adversary corrected its tests** ($model, \$$cost). [Run]($run_url)

$(git show --stat --format= HEAD | sed 's/^/    /')

$questions
<!-- cost:$cost --> <!-- dispute-answered -->
<!-- tests-lock:$(tests_lock) -->"
      set_stage "$n" code
      dispatch pipeline-coder.yml main "$n" "issue=$n" "round=$((r + 1))"
      exit 0
    fi
    git commit -q -m "test: acceptance tests for #$n (adversary)"
    git push -q origin "HEAD:$branch"
    comment "$n" "🧪 **Adversary wrote the tests** ($model, \$$cost). [Run]($run_url)

$(git show --stat --format= HEAD | sed 's/^/    /')

**Assumptions where the criteria were unclear:**
$questions
<!-- cost:$cost -->
<!-- tests-lock:$(tests_lock) -->"
    set_stage "$n" code
    dispatch pipeline-coder.yml main "$n" "issue=$n" "round=1"
    ;;

  code)
    r=${ROUND:-1}
    keep_only '.' "$PROTECTED"
    dropped=$(cat .pipeline/dropped.txt)
    if git diff --cached --quiet; then
      # No changes but notes: usually the coder thinks a test is wrong. Ask the adversary to look at the
      # test once (cheaper than more coder rounds); a second time, a human decides.
      if [[ -f .pipeline/coder-notes.md && -z $(markers "$n" dispute) ]]; then
        comment "$n" "⚖️ Coder round $r made no changes and says a test may be wrong. Asking the adversary to check its tests.

$(clip .pipeline/coder-notes.md)
<!-- cost:$cost --> <!-- coder-round:$r --> <!-- dispute:$r -->"
        set_stage "$n" tests
        dispatch pipeline-adversary-tests.yml main "$n" "issue=$n"
        exit 0
      fi
      # The adversary just corrected a disputed test and the code was already right: nothing to change,
      # so check it again with CI (free) instead of stalling.
      last=$(bot_comments "$n" | jq -r '[.[] | select(.body | contains("<!-- feedback -->") or contains("<!-- dispute-answered -->"))] | last | .body // empty')
      if [[ $last == *"corrected its tests"* && -n $(pr_for_branch "$branch") ]]; then
        comment "$n" "Coder round $r made no changes: the code already fits the corrected tests. Next: CI runs again. <!-- cost:$cost --> <!-- coder-round:$r -->"
        set_stage "$n" ci
        dispatch pipeline-ci.yml "$branch" "$n" "issue=$n"
        exit 0
      fi
      err=$(run_error "$exec_file" || true); [[ -n $err ]] && err=" The AI run ended with an error: \`$err\`"
      comment "$n" "Coder round $r made no changes.$err <!-- cost:$cost --> <!-- coder-round:$r -->"
      stall "$n" "the coder made no changes in round $r"
      exit 0
    fi
    git commit -q -m "Task #$n round $r ($model)"
    git push -q origin "HEAD:$branch"
    notes="_No notes._"
    if [[ -f .pipeline/coder-notes.md ]]; then notes=$(clip .pipeline/coder-notes.md); fi
    # One plain-English sentence for Kirsten about what this task changed; the progress page shows it.
    result=""
    if [[ -s .pipeline/result.md ]]; then result="<!-- result:$(head -c 600 .pipeline/result.md | tr '\n' ' ' | base64 -w0) -->"; fi
    pr=$(pr_for_branch "$branch")
    if [[ -z $pr ]]; then
      title=$(gh issue view "$n" --json title -q .title)
      url=$(gh pr create --base main --head "$branch" --title "Task #$n: $title" \
        --body "Implements #$n. Built by the coder agent and tested by the adversary. Research-lane changes merge automatically once every check is green and the adversary approves; changes to files the live trading run loads wait for Kirsten.")
      pr=${url##*/}
    fi
    body="**Coder round $r** ($model, \$$cost). [Run]($run_url)

$notes"
    if [[ -n $dropped ]]; then
      body+=$'\n\nChanges thrown away because the coder may not touch these files:\n```\n'"$dropped"$'\n```'
    fi
    comment "$pr" "$body"
    comment "$n" "🔨 Coder round $r pushed to #$pr ($model, \$$cost). <!-- cost:$cost --> <!-- coder-round:$r --> $result"
    set_stage "$n" ci
    dispatch pipeline-ci.yml "$branch" "$n" "issue=$n"
    ;;

  review)
    pr=${PR:?PR must be set}
    sha_reviewed=$(git rev-parse HEAD)
    keep_only "$TESTS_ALLOW" "$VENDOR_RE"
    added_tests=false
    if ! git diff --cached --quiet; then
      git commit -q -m "test: regression tests for #$n from review (adversary)"
      git push -q origin "HEAD:$branch"
      added_tests=true
    fi
    verdict=$(jq -r '.verdict // empty' .pipeline/verdict.json 2>/dev/null || true)
    summary=$(jq -r '.summary // empty' .pipeline/verdict.json 2>/dev/null || true)
    findings=$(jq -r '.findings[]? | "- **\(.severity)**: \(.detail)"' .pipeline/verdict.json 2>/dev/null || true)
    if [[ ! $verdict =~ ^(approve|request_changes|escalate)$ ]]; then
      # The reviewer crashed before doing anything (an API hiccup: no verdict and nothing spent). That is
      # not the coder's fault, so run the review again, at most twice for the same commit, instead of
      # sending the task back to the coder.
      if [[ $cost =~ ^0(\.0*)?$ ]] && (( $(markers "$n" review-crash | grep -cx "$sha_reviewed") < 2 )); then
        comment "$n" "🔁 The review of #$pr stopped before it started (\$0 spent). Running it again. [Run]($run_url)
<!-- review-crash:$sha_reviewed -->"
        out "verdict=retry"
        out "reason=the reviewer crashed before starting"
        exit 0
      fi
      verdict=request_changes
      summary="The reviewer did not leave a valid verdict, so this round counts as changes requested."
    fi
    if [[ $added_tests == true && $verdict == approve ]]; then
      verdict=request_changes
      summary+=" The reviewer added new tests, so the coder must make them pass before this can merge."
    fi
    body="**Adversary verdict: \`$verdict\`** ($model, \$$cost). [Run]($run_url)

$summary"
    if [[ -n $findings ]]; then body+=$'\n\n'"$findings"; fi
    if [[ $added_tests == true ]]; then
      body+=$'\n\nNew tests added:\n'"$(git show --stat --format= HEAD | sed 's/^/    /')"
    fi
    comment "$pr" "$body"
    lock=""
    if [[ $added_tests == true ]]; then lock="<!-- tests-lock:$(tests_lock) -->"; fi
    approved=""
    if [[ $verdict == approve ]]; then approved="<!-- approved-changes:$(cat .pipeline/change-hash) -->"; fi
    comment "$n" "🔍 Review of #$pr: \`$verdict\` (\$$cost).
<!-- cost:$cost -->
$lock$approved"
    if [[ $verdict != approve ]]; then
      comment "$n" "**Feedback for the coder** (adversary review of ${sha_reviewed:0:7}):

$summary

$findings
<!-- feedback -->"
    fi
    out "verdict=$verdict"
    out "reason=$summary"
    ;;
esac
