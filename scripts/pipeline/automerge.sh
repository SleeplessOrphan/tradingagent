#!/usr/bin/env bash
# Merges PRs that Kirsten's project threads open, so she doesn't have to (Kirsten 29 Nov: "the auto dev should be
# doing the merging not me"). A PR merges itself when ALL of these hold:
#   - it targets main from a branch in this repository (never a fork), opened by Kirsten's account or the bot
#   - it isn't a pipeline task or revert PR (the pipeline merges those itself), isn't a draft, and carries none of
#     the hold labels in models.yaml (hold, do-not-merge, needs-kirsten)
#   - every check on its last commit has finished green (tests, no-generated, vendor-data, ...)
#   - GitHub says it merges cleanly
#   - if it touches a file live trading loads, live changes may merge themselves today (models.yaml live_merge);
#     otherwise it is labelled needs-kirsten and she is told once on the alerts issue
# Env: PR (optional: check just this one)
source "$(dirname "$0")/lib.sh"
pipeline_on || { log "pipeline is off here"; exit 0; }
ensure_labels
holds=$(cfg '.automerge_hold_labels | join("|")')
live_list=$(live_files)

prs=${PR:-$(gh api "repos/$GH_REPO/pulls?state=open&base=main&per_page=50" --jq '.[].number')}
for pr in $prs; do
  info=$(gh api "repos/$GH_REPO/pulls/$pr")
  read -r state draft author head_repo head_ref sha < <(jq -r '[.state, .draft, .user.login, .head.repo.full_name, .head.ref, .head.sha] | @tsv' <<<"$info")
  labels=$(jq -r '.labels[].name' <<<"$info")
  why=""
  [[ $state == open ]] || continue
  [[ $draft == false ]] || why="it is a draft"
  [[ ${head_repo,,} == "${GH_REPO,,}" ]] || why="it comes from another repository"
  [[ $author == "$OWNER" || $author == "$BOT" ]] || why="it was opened by $author, not Kirsten's account"
  [[ $head_ref == task/* || $head_ref == revert/* ]] && continue   # the pipeline merges these itself
  # A live PR that was waiting for Kirsten can go once live changes may merge themselves again.
  if grep -qx needs-kirsten <<<"$labels" && live_merge_auto; then remove_labels "$pr" needs-kirsten; labels=$(grep -vx needs-kirsten <<<"$labels" || true); fi
  grep -qxE "$holds" <<<"$labels" && why="it has a hold label"
  if [[ -n $why ]]; then echo "#$pr: not merging, $why"; continue; fi

  # Every check on the last commit finished green (skipped and neutral count as fine).
  checks=$(gh api "repos/$GH_REPO/commits/$sha/check-runs?per_page=100" --jq '.check_runs[] | "\(.name)\t\(.status)\t\(.conclusion)"')
  if [[ -z $checks ]]; then echo "#$pr: no checks have run yet"; continue; fi
  if grep -qvP '\tcompleted\t' <<<"$checks"; then echo "#$pr: checks still running"; continue; fi
  bad=$(awk -F'\t' '$3 !~ /^(success|skipped|neutral)$/ {print $1 " (" $3 ")"}' <<<"$checks")
  if [[ -n $bad ]]; then echo "#$pr: checks not green: $bad"; continue; fi
  grep -qP '^test\tcompleted\tsuccess$' <<<"$checks" || { echo "#$pr: the test suite hasn't passed on this commit"; continue; }

  mstate=$(jq -r .mergeable_state <<<"$info")
  if [[ $mstate == unknown ]]; then sleep 5; mstate=$(gh api "repos/$GH_REPO/pulls/$pr" --jq .mergeable_state); fi
  if [[ $mstate == dirty ]]; then
    if ! grep -qF "<!-- automerge-conflict:$sha -->" <<<"$(gh api "repos/$GH_REPO/issues/$pr/comments" --jq '.[].body')"; then
      comment "$pr" "This PR conflicts with main, so it can't merge on its own. The thread that opened it needs to bring it up to date. <!-- automerge-conflict:$sha -->"
    fi
    echo "#$pr: conflicts with main"; continue
  fi
  [[ $mstate =~ ^(clean|unstable|has_hooks)$ ]] || { echo "#$pr: GitHub says $mstate"; continue; }

  files=$(gh api "repos/$GH_REPO/pulls/$pr/files?per_page=100" --paginate --jq '.[].filename')
  live=$(grep -xFf <(echo "$live_list") <<<"$files" || true)
  if [[ -n $live ]] && ! live_merge_auto; then
    add_labels "$pr" needs-kirsten lane:live
    alert "PR #$pr is green but changes live-trading files, so it waits for you (models.yaml live_merge):
$(sed 's/^/- `/; s/$/`/' <<<"$live")
Merge it to accept it, or close it to drop it."
    echo "#$pr: live change, waiting for Kirsten"; continue
  fi

  method=squash
  if ! gh api -X PUT "repos/$GH_REPO/pulls/$pr/merge" -f merge_method=squash -f sha="$sha" >/dev/null 2>&1; then
    method=merge
    gh api -X PUT "repos/$GH_REPO/pulls/$pr/merge" -f merge_method=merge -f sha="$sha" >/dev/null || { echo "#$pr: merge refused"; continue; }
  fi
  gh api -X DELETE "repos/$GH_REPO/git/refs/heads/$head_ref" >/dev/null 2>&1 || true
  title=$(jq -r .title <<<"$info")
  note=""; [[ -n $live ]] && note=" It changes live-trading files (merged on its own because of the live_merge setting)."
  comment "$(alerts_issue)" "🔀 Merged PR #$pr on its own: $title. Every check was green.$note"   # a record, no email
  echo "#$pr: merged ($method)"
done
