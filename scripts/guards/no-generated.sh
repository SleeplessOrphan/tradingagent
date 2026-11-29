#!/usr/bin/env bash
# On every branch: fails if the branch changes the generated dashboard files (docs/data.json, docs/index.html).
# Those are rebuilt on main by the workflows; committing them on a branch causes conflicts (Kirsten's PR rule).
source "$(dirname "$0")/../pipeline/lib.sh"
base=${1:?base commit} branch=${2:?branch}
[[ $branch == main ]] && { echo "main builds the dashboard itself; no-generated skipped."; exit 0; }
bad=$(git diff --name-only "$base" HEAD | grep -E "$GENERATED_RE" || true)
if [[ -n $bad ]]; then
  echo "::error::This branch changes generated dashboard files. Remove them from the branch:"; echo "$bad"
  exit 1
fi
echo "no-generated passed"
