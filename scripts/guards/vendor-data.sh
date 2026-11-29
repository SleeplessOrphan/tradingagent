#!/usr/bin/env bash
# On every branch: fails if the branch adds or changes a plain copy of market data we don't own (Alpaca or
# Databento option prices). The repo is public; only the encrypted copy in data/vendor/ may be committed.
source "$(dirname "$0")/../pipeline/lib.sh"
base=${1:?base commit} branch=${2:?branch}
bad=$(git diff --name-only --diff-filter=AM "$base" HEAD | grep -E "$VENDOR_RE" | grep -vE '^data/vendor/.*\.enc$' || true)
if [[ -n $bad ]]; then
  echo "::error::This branch commits plain vendor price data, which must never be public. Keep it encrypted in data/vendor/:"; echo "$bad"
  exit 1
fi
echo "vendor-data passed"
