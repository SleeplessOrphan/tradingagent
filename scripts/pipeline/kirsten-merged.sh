#!/usr/bin/env bash
# Kirsten merged (or closed) a live-lane task PR. Merged: run the after-merge check, exactly as an automatic
# merge would. Closed without merging: the task stalls, so the queue waits for her decision on it.
# Env: PR, BRANCH (task/N), MERGED (true|false), SHA (merge commit)
source "$(dirname "$0")/lib.sh"
pipeline_on || exit 0
n=${BRANCH#task/}
if [[ $MERGED == true ]]; then
  remove_labels "$n" stalled
  add_labels "$n" in-progress
  comment "$n" "🔀 Kirsten merged #$PR as ${SHA:0:7}. Next: the after-merge check on main.
<!-- merged:$SHA -->"
  set_stage "$n" aftermerge
  dispatch pipeline-aftermerge.yml main "$n" "sha=$SHA" "issue=$n" "mode=task"
else
  stall "$n" "Kirsten closed #$PR without merging it. Close this task to drop it, or re-queue it (remove \`stalled\`, add \`queued\` and \`restart\`) to try again from scratch"
fi
