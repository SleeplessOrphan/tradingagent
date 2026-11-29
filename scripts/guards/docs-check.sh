#!/usr/bin/env bash
# On agent branches: fails when code changed but neither handbook/, README.md nor CHANGELOG.md did, so every
# change is explained in plain English (aim A6). docs/ is the generated dashboard, not documentation.
set -euo pipefail
base=${1:?base commit} branch=${2:?branch}
if [[ $branch != task/* ]]; then echo "Not an agent branch ($branch); docs-check skipped."; exit 0; fi
changed=$(git diff --name-only "$base" HEAD)
echo "Changed files:"; echo "$changed" | sed 's/^/  /'
if grep -qE '^(agent|research)/.*\.py$' <<<"$changed" && ! grep -qE '^(handbook/|README\.md$|CHANGELOG\.md$)' <<<"$changed"; then
  echo "::error::Code changed but handbook/, README.md and CHANGELOG.md did not. Explain the change in the same pull request."
  exit 1
fi
echo "docs-check passed"
