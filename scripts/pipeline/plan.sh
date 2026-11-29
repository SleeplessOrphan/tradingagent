#!/usr/bin/env bash
# Runs before and after the planner agent.  plan.sh prepare | plan.sh publish <execution-file>
#
# The planner keeps a rolling queue: once fewer than limits.min_queue tasks are open (queued, in progress or
# stalled), it tops the queue back up to limits.wave_size small tasks. Each plan is saved as a comment on the
# "Planner output" issue, keyed by a fingerprint of spec/app.md, the planner prompt and every task so far. If a run fails after planning, the next run reuses the saved plan instead of paying for the planner
# again, and the same wave is never planned twice.
source "$(dirname "$0")/lib.sh"
mkdir -p .pipeline

out() { echo "$1" >> "$GITHUB_OUTPUT"; }

finished_tasks() {   # every task issue so far, open or closed, with its state
  for l in queued in-progress stalled done task; do
    gh issue list --label "$l" --state all --limit 500 --json number,state -q '.[] | "\(.number):\(.state)"'
  done | sort -u | tr '\n' ','
}
spec_hash() { { cat spec/app.md "$KIT/prompts/planner.md"; finished_tasks; } | sha256sum | cut -c1-16; }

plans_issue() {
  local n
  n=$(gh issue list --label plans --state all --json number -q '.[0].number // empty')
  if [[ -z $n ]]; then
    gh label create plans --force --color ededed >/dev/null 2>&1 || true
    n=$(gh issue create --title "Planner output" --label plans \
      --body "The planner saves each plan here so a failed run can be finished without planning again. No action needed." |
      grep -oE '[0-9]+$')
    gh issue close "$n" >/dev/null
  fi
  echo "$n"
}

case "$1" in
  prepare)
    if ! pipeline_on; then log "pipeline is off here"; out "skip=true"; exit 0; fi
    if ! grep -qE '^status:[[:space:]]*ready[[:space:]]*$' spec/app.md; then
      log "spec/app.md is not marked 'status: ready'; nothing to plan"
      out "skip=true"; exit 0
    fi
    if paused; then log "paused"; out "skip=true"; exit 0; fi
    ensure_labels
    open_tasks=$(for l in queued in-progress stalled; do gh issue list --label "$l" --state open --limit 300 --json number -q '.[].number'; done | sort -u | grep -c . || true)
    if (( open_tasks >= $(cfg .limits.min_queue) )); then
      log "$open_tasks tasks are still open (top-up starts below $(cfg .limits.min_queue)); nothing to plan"
      out "skip=true"; exit 0
    fi
    room=$(( $(cfg .limits.wave_size) - open_tasks ))
    spent=$(month_spend); cap=$(cfg '.limits.monthly_usd // 0')
    # Over the monthly limit, unless Kirsten closed this month's budget pause issue ("carry on anyway").
    carry_on=$(gh issue list --label pause --state closed --limit 100 --json body -q '.[].body' | grep -cF "<!-- budget-month:$(date -u +%Y-%m) -->" || true)
    if awk -v s="$spent" -v c="$cap" 'BEGIN {exit !(c > 0 && s >= c)}' && (( carry_on == 0 )); then
      log "this month's AI spend (\$$spent) has reached the \$$cap limit; not planning"
      out "skip=true"; exit 0
    fi
    hash=$(spec_hash)
    store=$(plans_issue)
    out "hash=$hash"
    if markers "$store" published | grep -qx "$hash"; then
      log "this version of the spec ($hash) has already been turned into tasks"
      out "skip=true"; exit 0
    fi
    saved=$(last_marker "$store" "plan-$hash")
    if [[ -n $saved ]]; then
      base64 -d <<<"$saved" > .pipeline/plan.json
      echo "$room" > .pipeline/wave-size.txt
      log "reusing the saved plan for spec $hash; the planner agent will not run"
      out "skip=false"; out "reuse=true"; exit 0
    fi
    # gh treats several labels as AND, so collect each label on its own and merge.
    for l in queued in-progress stalled done task; do
      gh issue list --state all --label "$l" --limit 300 --json number,title,state,body,labels
    done | jq -s 'add | unique_by(.number) | map(.labels |= map(.name))' > .pipeline/existing-issues.json
    # What each finished task delivered, in the coder's own one-line summary for Kirsten.
    for d in $(jq -r '.[] | select(.labels | index("done")) | .number' .pipeline/existing-issues.json); do
      r=$(all_markers "$d" result | tail -1 | base64 -d 2>/dev/null | tr '\n' ' ' || true)
      [[ -n $r ]] && printf -- '- #%s: %s\n' "$d" "$r"
    done > .pipeline/finished-results.md
    echo "$room" > .pipeline/wave-size.txt
    out "room=$room"
    cp "$KIT/prompts/planner.md" .pipeline/instructions.md
    out "skip=false"
    out "reuse=false"
    out "model=$(cfg .roles.planner.model)"
    out "max_turns=$(cfg .roles.planner.max_turns)"
    ;;

  publish)
    hash=${HASH:?HASH must be set}
    store=$(plans_issue)
    cost=$(run_cost "${2:-}")
    if ! jq -e '.tasks | type == "array"' .pipeline/plan.json >/dev/null 2>&1; then
      alert "The planner ran but did not produce a valid plan (cost \$$cost). See run $GITHUB_SERVER_URL/$GH_REPO/actions/runs/$GITHUB_RUN_ID"
      exit 1
    fi
    if [[ ${REUSE:-false} != true ]]; then
      # Save the plan before creating anything, so a failure below never means paying to plan again.
      saved=$(jq -c . .pipeline/plan.json | base64 -w0)
      if (( ${#saved} < 60000 )); then
        comment "$store" "Plan for spec \`$hash\` ($(jq '.tasks | length' .pipeline/plan.json) tasks, \$$cost), from run $GITHUB_SERVER_URL/$GH_REPO/actions/runs/$GITHUB_RUN_ID
<!-- cost:$cost -->
<!-- plan-$hash:$saved -->"
      fi
    fi
    created=()
    count=$(jq '.tasks | length' .pipeline/plan.json)
    wave=$(cat .pipeline/wave-size.txt 2>/dev/null || cfg .limits.wave_size)
    (( count > wave )) && count=$wave   # never more than the room in the queue, whatever the planner wrote
    for i in $(seq 0 $((count - 1))); do
      title=$(jq -r --argjson i "$i" '.tasks[$i].title' .pipeline/plan.json)
      aim=$(jq -r --argjson i "$i" '.tasks[$i].aim // ""' .pipeline/plan.json | grep -oE '^A[1-6]$' || true)
      run=$(jq -r --argjson i "$i" '.tasks[$i].run // ""' .pipeline/plan.json | grep -oE '^research\.[a-z0-9_.]+$' || true)
      body=$(jq -r --argjson i "$i" --arg sha "$GITHUB_SHA" --arg hash "$hash" \
        '.tasks[$i] | (if (.story // "") != "" then "**\(.story)**\n\n" else "" end)
          + (if (.aim // "") != "" then "**Aim:** \(.aim). **Expected lane:** \(.lane // "research").\n\n" else "" end)
          + "\(.body)\n\n---\n_Planned from spec \($hash) at commit \($sha)._"' .pipeline/plan.json)
      if [[ -n $run ]]; then body+=$'\n'"_After the merge, the research-run workflow runs \`python -m $run\` on real prices._ <!-- run:$run -->"; fi
      labels=(--label queued); [[ -n $aim ]] && labels+=(--label "aim:$aim")
      url=$(gh issue create --title "$title" --body "$body" "${labels[@]}")
      created+=("#${url##*/}")
    done
    comment "$store" "Tasks created for spec \`$hash\`: ${created[*]:-none}
<!-- published:$hash -->"
    assumptions=$(jq -r '.assumptions[]? | "- " + .' .pipeline/plan.json)
    if ((${#created[@]})); then
      alert "Planner created ${#created[@]} task(s): ${created[*]} (cost \$$cost).${assumptions:+

Assumptions it made where the spec was unclear:
$assumptions}"
      dispatch pipeline-dispatcher.yml main ""
    else
      alert "The planner found nothing new to do for this spec (cost \$$cost). Edit spec/app.md to give it more, or leave it resting."
    fi
    ;;
esac
