#!/usr/bin/env bash
# Shared helpers for the auto coding pipeline. Every pipeline script sources this file.
# Ported from SleeplessOrphan/testauto and adapted for the trading agent (Python, GitHub Pages, two lanes).
# Needs: GH_TOKEN and GH_REPO in the environment, plus gh, jq, yq and python3 (all on GitHub's ubuntu runners).
set -euo pipefail

: "${GH_REPO:?GH_REPO must be set}"
OWNER="${GH_REPO%%/*}"
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # folder that holds scripts/, prompts/, models.yaml
CFG="$KIT/models.yaml"
BOT="github-actions[bot]"
STAGES=(tests code ci review kirsten aftermerge)

cfg() { yq -r "$1" "$CFG"; }
cfg_re() { yq -r ".paths.$1 | join(\"|\")" "$CFG"; }   # one regex from a list in models.yaml

# The pipeline only runs in its home repository and only while the repo variable PIPELINE_ON is "true".
# The contest fork has another name and no variables, so every pipeline step stops here.
pipeline_on() {
  [[ ${GH_REPO,,} == "$(cfg .home_repo | tr '[:upper:]' '[:lower:]')" && ${PIPELINE_ON:-} == true ]]
}

log() { echo "::notice::$*"; }

label_color() {
  case "$1" in
    stalled|alerts) echo d73a4a ;; pause) echo fbca04 ;; done) echo 0e8a16 ;;
    in-progress) echo 1d76db ;; queued|task) echo c5def5 ;; needs-kirsten|lane:live) echo e99695 ;;
    lane:research) echo bfdadc ;; aim:*) echo d4c5f9 ;; *) echo ededed ;;
  esac
}

ensure_labels() {
  local l
  for l in task queued in-progress stalled done pause alerts restart plans needs-kirsten lane:research lane:live \
           aim:A1 aim:A2 aim:A3 aim:A4 aim:A5 aim:A6 "${STAGES[@]/#/stage:}"; do
    gh label create "$l" --force --color "$(label_color "$l")" >/dev/null 2>&1 || true
  done
}

labels_of() { gh issue view "$1" --json labels -q '.labels[].name'; }

remove_labels() { # issue label...
  local n=$1 cur l; shift
  cur=$(labels_of "$n")
  for l in "$@"; do
    if grep -qxF "$l" <<<"$cur"; then gh issue edit "$n" --remove-label "$l" >/dev/null; fi
  done
}

add_labels() { local n=$1 l; shift; for l in "$@"; do gh issue edit "$n" --add-label "$l" >/dev/null; done; }

# Files no agent may change (models.yaml paths.protected): the champion, the risk limits and daily guard, the gate
# and scoring, the real-price rules, the pipeline itself, the spec, data, logs and the generated dashboard.
PROTECTED_RE=$(cfg_re protected)
VENDOR_RE=$(cfg_re vendor_data)
GENERATED_RE=$(cfg_re generated)

set_stage() { # issue stage
  local n=$1 s=$2 rm=() x
  for x in "${STAGES[@]}"; do [[ $x == "$s" ]] || rm+=("stage:$x"); done
  remove_labels "$n" "${rm[@]}"
  add_labels "$n" "stage:$s"
}

current_stage() { labels_of "$1" | grep -oP '^stage:\K.*' | head -1 || true; }

comment() { gh issue comment "$1" --body "$2" >/dev/null; }   # works on PRs too

# Bot comments on an issue since the current attempt started, as a JSON array of {id, body}.
bot_comments() {
  gh api "repos/$GH_REPO/issues/$1/comments" --paginate \
    --jq ".[] | select(.user.login==\"$BOT\") | {id, body}" |
  jq -s '. as $all
    | ([range(0; length) | select($all[.].body | contains("<!-- attempt-start -->"))] | last // 0) as $i
    | $all[$i:]'
}

# Values of <!-- name:VALUE --> markers in this attempt's bot comments, oldest first.
markers() { bot_comments "$1" | jq -r '.[].body' | grep -oP "<!-- $2:\K[^ ]+(?= -->)" || true; }

last_marker() { markers "$1" "$2" | tail -1; }

# Body of the newest bot comment in this attempt that contains the given text.
last_body_with() { bot_comments "$1" | jq -r --arg m "$2" '[.[] | select(.body | contains($m))] | last | .body // empty'; }

task_cost() { markers "$1" cost | awk '{s+=$1} END {printf "%.2f", s+0}'; }

# Re-queuing a stalled task is a person asking for more tries, so the round limit and the budget count
# again from the last resume. The resume comment records the round it resumed from.
resume_base() { local b; b=$(last_marker "$1" resume-round); echo "${b:-0}"; }

spend_since_resume() {
  bot_comments "$1" | jq -r '. as $a
    | ([range(0; length) | select($a[.].body | contains("<!-- resume-round:"))] | last // 0) as $i
    | $a[$i:][].body' | grep -oP "<!-- cost:\K[^ ]+(?= -->)" | awk '{s+=$1} END {printf "%.2f", s+0}'
}

over_budget() { awk -v c="$(spend_since_resume "$1")" -v cap="$(cfg .limits.per_task_usd)" 'BEGIN {exit !(c >= cap)}'; }

# AI spend recorded this calendar month (UTC), from the cost markers on every issue and PR.
month_spend() {
  gh api "repos/$GH_REPO/issues/comments?since=$(date -u +%Y-%m-01T00:00:00Z)&per_page=100" --paginate \
    --jq ".[] | select(.user.login==\"$BOT\" and (.created_at >= \"$(date -u +%Y-%m-01T00:00:00Z)\")) | .body" |
    { grep -oP "<!-- cost:\K[^ ]+(?= -->)" || true; } | awk '{s+=$1} END {printf "%.2f", s+0}'
}

# Every bot comment on the issue, ignoring attempts.
all_markers() {
  gh api "repos/$GH_REPO/issues/$1/comments" --paginate --jq ".[] | select(.user.login==\"$BOT\") | .body" |
    grep -oP "<!-- $2:\K[^ ]+(?= -->)" || true
}

# Fingerprint of the task's own changes: the diff from where the branch meets main to HEAD. Merging main
# into the branch leaves it unchanged, so an approval survives that.
change_hash() { git diff "$(git merge-base origin/main HEAD)" HEAD | sha256sum | cut -c1-16; }

last_round() { last_marker "$1" coder-round || true; }

# Cost of one claude-code-action run, read from its execution file.
run_cost() {
  local f=${1:-}
  [[ -n $f && -f $f ]] || { echo 0; return; }
  jq -r '[.[]? | select(.type=="result") | .total_cost_usd // 0] | last // 0' "$f" 2>/dev/null || echo 0
}

# When the AI run ended with an error before doing any work, the error text it gave (for example an API
# message about credit or a bad model name), cut to 300 characters. Empty when there was no error.
run_error() {
  local f=${1:-}
  [[ -n $f && -f $f ]] || return 0
  jq -r '[.[]? | select(.type=="result" and .is_error==true) | (.result // .error // .subtype // "unknown error") | tostring] | last // empty' "$f" 2>/dev/null |
    tr '\n' ' ' | cut -c1-300
}

paused() { [[ -n $(gh issue list --label pause --state open --json number -q '.[0].number // empty') ]]; }

# GitHub doesn't count check runs from workflow_dispatch runs towards a PR's required checks (the merge box
# shows them as "Expected - Waiting for status"). So the pipeline also reports each result as a commit
# status with the same name, which does count. Usage: report_status <sha> <context> <success|failure> [description]
report_status() {
  local sha=$1 ctx=$2 state=$3 desc=${4:-}
  gh api -X POST "repos/$GH_REPO/statuses/$sha" -f state="$state" -f context="$ctx" \
    -f target_url="$GITHUB_SERVER_URL/$GH_REPO/actions/runs/$GITHUB_RUN_ID" -f description="${desc:0:140}" >/dev/null \
    || echo "::warning::could not report status $ctx on ${sha:0:7}"
}

alerts_issue() {
  local n
  # Open one first; else reuse a closed one (comments on it still email you) instead of making a duplicate.
  n=$(gh issue list --label alerts --state open --json number -q 'sort_by(.number) | .[0].number // empty')
  [[ -n $n ]] || n=$(gh issue list --label alerts --state closed --json number -q 'sort_by(.number) | .[0].number // empty')
  if [[ -z $n ]]; then
    n=$(gh issue create --title "System alerts" --label alerts \
      --body "The pipeline posts stalls, reverts, budget stops and planning reports here. Subscribe to this issue to get them by email." |
      grep -oE '[0-9]+$')
  fi
  echo "$n"
}

alert() { comment "$(alerts_issue)" "@$OWNER $1"; }

# Every required check (models.yaml required_checks) is a green commit status on this commit. The pipeline
# merges with the built-in token, so it enforces the gate itself instead of relying on a branch ruleset
# (a ruleset would also block the trading and loop workflows that push straight to main).
missing_checks() { # sha -> prints each required check that isn't green
  local sha=$1 have c
  have=$(gh api "repos/$GH_REPO/commits/$sha/statuses?per_page=100" --paginate \
    --jq '.[] | "\(.context)\t\(.state)"' | awk -F'\t' '!seen[$1]++' )   # newest status per check comes first
  for c in $(cfg '.required_checks[]'); do
    grep -qxF "$c"$'\tsuccess' <<<"$have" || echo "$c"
  done
}

# Does a live-trading change merge itself today? (models.yaml live_merge)
live_merge_auto() {
  case $(cfg '.live_merge // "kirsten"') in
    auto) return 0 ;;
    practice) [[ $(date -u +%F) < "$(cfg '.live_merge_auto_until')" || $(date -u +%F) == "$(cfg '.live_merge_auto_until')" ]] ;;
    *) return 1 ;;
  esac
}

# Files the live trading run loads, worked out from imports on the checked-out commit (one path per line).
# Also the files that pick what trades: the champion and the live model switch.
live_files() {
  python3 "$KIT/scripts/pipeline/live_files.py" . $(cfg '.live_entrypoints | join(" ")')
  printf '%s\n' requirements.txt scores/champion.json state/live_model.json
}

# Start the next workflow, unless the kill switch is on. When paused, leave a note so resume.sh can pick it up.
dispatch() { # workflow ref issue-or-empty key=value...
  local wf=$1 ref=$2 n=$3 kv args=(); shift 3
  for kv in "$@"; do args+=(-f "$kv"); done
  if paused; then
    if [[ -n $n ]]; then
      local next
      next=$(jq -cn --arg wf "$wf" --arg ref "$ref" '{wf:$wf, ref:$ref, inputs:$ARGS.positional}' --args "$@" | base64 -w0)
      comment "$n" "⏸️ Paused before \`$wf\`. Close the pause issue to carry on from here.
<!-- paused-next:$next -->"
    fi
    log "paused: not starting $wf"
    return 0
  fi
  # CI and review always run from main's workflow files, so a task branch made before a pipeline change can't
  # run with outdated settings or permissions; the branch to check is passed as an input instead.
  if [[ $wf =~ ^pipeline-(ci|adversary-review)\.yml$ && $ref != main ]]; then args+=(-f "branch=$ref"); ref=main; fi
  # Retry: GitHub sometimes answers a dispatch with a temporary HTTP 500, which would stop the chain.
  local wait
  for wait in 10 30 60 0; do
    gh workflow run "$wf" --ref "$ref" "${args[@]}" && break
    (( wait )) || return 1
    sleep "$wait"
  done
  log "started $wf on $ref $*"
}

stall() { # issue reason [log-lines]
  local n=$1 reason=$2 details=${3:-} body
  remove_labels "$n" in-progress
  add_labels "$n" stalled
  body="🛑 **Stalled:** $reason"
  if [[ -n $details ]]; then
    body+=$'\n\n<details><summary>Last log lines</summary>\n\n```\n'"$details"$'\n```\n</details>'
  fi
  body+=$'\n\nTo retry, remove the `stalled` label and add `queued`: it picks up where it stopped. To start over from scratch, also add `restart`.'
  comment "$n" "$body"
  alert "Task #$n stalled: $reason"
  dispatch pipeline-dispatcher.yml main ""
}

# Fingerprint of every file under tests/, so CI can tell whether anyone but the adversary changed them.
tests_lock() {
  if [[ -d tests ]]; then
    find tests -type f -not -path '*/__pycache__/*' -not -name '*.pyc' -print0 | sort -z | xargs -0 -r sha256sum
  fi | jq -R -s -c 'split("\n") | map(select(length > 0) | capture("^(?<h>[0-9a-f]+)  (?<p>.+)$") | {(.p): .h}) | add // {}' | base64 -w0
}

# Throw away changes outside what this agent may touch. allow/deny are extended regexes on the path.
keep_only() { # allow-regex deny-regex
  local allow=$1 deny=$2 f dropped=()
  git add -A
  while IFS= read -r f; do
    [[ -z $f ]] && continue
    if [[ ! $f =~ $allow ]] || [[ -n $deny && $f =~ $deny ]]; then
      if git cat-file -e "HEAD:$f" 2>/dev/null; then
        git restore --source=HEAD --staged --worktree -- "$f"
      else
        git rm -q --cached -f -- "$f"; rm -f -- "$f"
      fi
      dropped+=("$f")
    fi
  done < <(git diff --cached --name-only)
  if ((${#dropped[@]})); then printf '%s\n' "${dropped[@]}" > .pipeline/dropped.txt; else : > .pipeline/dropped.txt; fi
}

git_push_setup() { # name
  git config user.name "$1"
  git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
  git remote set-url origin "https://x-access-token:${GH_TOKEN}@github.com/${GH_REPO}.git"
}

pr_for_branch() { gh pr list --head "$1" --state open --json number -q '.[0].number // empty'; }
