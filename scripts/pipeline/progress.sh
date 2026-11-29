#!/usr/bin/env bash
# Rewrites the "Pipeline work" part of spec/progress.md on main: where the queue stands, this month's spend,
# and for each aim in spec/app.md the tasks done (with the coder's one-line result for Kirsten) and still to do.
# The "Measured so far" part between the measured markers is left exactly as it is.
# Run after every finished task. No AI calls.
source "$(dirname "$0")/lib.sh"
pipeline_on || exit 0
work="$RUNNER_TEMP/progress-main"
rm -rf "$work"
git clone -q --depth 1 "https://x-access-token:${GH_TOKEN}@github.com/${GH_REPO}.git" "$work"
cd "$work"
git_push_setup "pipeline-bot"

count() { gh issue list --label "$1" --state open --limit 300 --json number -q 'length'; }
aim_name() { grep -oP "^### $1\. \K.*" spec/app.md | head -1; }

section() {
  local status spent cap
  status=$(grep -oP '^status:\s*\K\S+' spec/app.md | head -1)
  spent=$(month_spend); cap=$(cfg .limits.monthly_usd)
  echo "## Pipeline work"
  echo
  echo "_Updated $(date -u '+%-d %B %Y, %H:%M') UTC by the pipeline. Spec status: \`${status:-unknown}\`._"
  echo
  echo "- Waiting in the queue: $(count queued). Being worked on: $(count in-progress). Waiting for Kirsten's merge: $(count stage:kirsten). Stalled: $(count stalled)."
  echo "- AI spend this month: \$$spent of the \$$cap limit."
  local a
  for a in A1 A2 A3 A4 A5 A6; do
    echo
    echo "### $a. $(aim_name "$a")"
    echo
    local rows
    rows=$(gh issue list --label "aim:$a" --state all --limit 300 --json number,title,state,labels \
      -q 'sort_by(.number) | .[] | [.number, .state, ([.labels[].name] | join(",")), .title] | @tsv')
    if [[ -z $rows ]]; then echo "No tasks yet."; continue; fi
    local num state labels title res
    while IFS=$'\t' read -r num state labels title; do
      if [[ $labels == *done* ]]; then
        res=$(all_markers "$num" result | tail -1 | base64 -d 2>/dev/null | tr '\n' ' ' || true)
        echo "- ✅ #$num $title${res:+: $res}"
      elif [[ $state == CLOSED ]]; then
        echo "- ✖️ #$num $title (closed without finishing)"
      elif [[ $labels == *stalled* ]]; then
        echo "- 🛑 #$num $title (stalled, needs a look)"
      elif [[ $labels == *stage:kirsten* ]]; then
        echo "- ⏳ #$num $title (waiting for Kirsten's merge)"
      elif [[ $labels == *in-progress* ]]; then
        echo "- 🔨 #$num $title (being worked on)"
      else
        echo "- ⬜ #$num $title (queued)"
      fi
    done <<<"$rows"
  done
}

new=$(section)
python3 - "$new" <<'PY'
import re, sys, pathlib
p = pathlib.Path("spec/progress.md")
text = p.read_text() if p.exists() else "<!-- pipeline:start -->\n<!-- pipeline:end -->\n"
block = "<!-- pipeline:start -->\n" + sys.argv[1].rstrip() + "\n<!-- pipeline:end -->"
if "<!-- pipeline:start -->" in text:
    text = re.sub(r"<!-- pipeline:start -->.*?<!-- pipeline:end -->", lambda _: block, text, flags=re.S)
else:
    text = text.rstrip() + "\n\n" + block + "\n"
p.write_text(text)
PY
git add spec/progress.md
git diff --cached --quiet && { log "progress unchanged"; exit 0; }
git commit -q -m "Pipeline progress update"
for i in 1 2 3 4 5; do
  git pull -q --rebase && git push -q && { log "progress updated"; exit 0; }
  git rebase --abort 2>/dev/null || true
  sleep $((i * 5))
done
echo "::warning::could not push spec/progress.md"
