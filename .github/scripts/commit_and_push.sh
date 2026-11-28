#!/usr/bin/env bash
# Commit the given data paths, then rebuild the dashboard on top of the latest main and push.
# The dashboard is regenerated after every rebase, so concurrent workflows (hourly Improve,
# Daily trade, Backtest) never conflict on docs/: each one commits its own files and a fresh page.
#   .github/scripts/commit_and_push.sh "commit message" path [path...]
set -u
MSG="$1"; shift
git config user.name "trading-agent-bot"
git config user.email "github-actions[bot]@users.noreply.github.com"
# one path at a time, skipping any that do not exist: a single missing path makes "git add a b c" add nothing
for p in "$@"; do
  if [ -e "$p" ] || git ls-files --error-unmatch -- "$p" >/dev/null 2>&1; then git add -A -- "$p"; else echo "skip missing $p"; fi
done
git diff --cached --quiet || git commit -q -m "$MSG"
for i in 1 2 3 4 5; do
  if ! git pull -q --rebase; then
    git rebase --abort 2>/dev/null
    sleep $((i * 5)); continue
  fi
  python -m agent.dashboard >/dev/null || echo "dashboard build failed (data still committed)"
  git add docs
  DASH=0
  if ! git diff --cached --quiet; then git commit -q -m "Dashboard"; DASH=1; fi
  if git push -q; then echo "pushed"; exit 0; fi
  [ "$DASH" = 1 ] && git reset -q --hard HEAD~1   # drop the dashboard commit; rebuilt next try
  sleep $((i * 5))
done
echo "::error::could not push after 5 attempts"
exit 1
