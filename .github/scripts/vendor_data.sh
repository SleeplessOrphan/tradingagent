#!/usr/bin/env bash
# Market data we don't own (Alpaca option prices) is kept ENCRYPTED in the public repo (Kirsten, 2026-11-29:
# "move any of that data that we don't own into the private folder"). Key: the DATABENTO_API_KEY repo secret,
# passed as VENDOR_DATA_KEY. If that secret is ever changed, run "pack" once with the old key's data first.
#   vendor_data.sh unpack   decrypt data/vendor/real_options.tgz.enc -> data/real_options/
#   vendor_data.sh pack     re-encrypt data/real_options/ only if its contents changed
set -euo pipefail
ENC=data/vendor/real_options.tgz.enc
SUM=data/vendor/real_options.sha256
DIR=data/real_options
mode="${1:-unpack}"
if [ -z "${VENDOR_DATA_KEY:-}" ]; then
  echo "::warning::VENDOR_DATA_KEY not set: real option prices unavailable, backtests fall back to estimated prices"
  exit 0
fi
plain_sum() {   # file names + contents only, so the same data always gives the same checksum
  (cd "$DIR" && find . -type f | LC_ALL=C sort | xargs sha256sum) | sha256sum | cut -d' ' -f1
}
if [ "$mode" = unpack ]; then
  [ -f "$ENC" ] || { echo "::warning::$ENC missing"; exit 0; }
  # never fails the job (the daily trade run must not stop over research data): warn instead
  if openssl enc -d -aes-256-cbc -pbkdf2 -pass env:VENDOR_DATA_KEY -in "$ENC" | tar xzf -; then
    echo "unpacked $(ls "$DIR" | wc -l) files into $DIR"
  else
    echo "::warning::could not decrypt $ENC: backtests fall back to estimated prices"
  fi
elif [ "$mode" = pack ]; then
  [ -d "$DIR" ] || exit 0
  mkdir -p data/vendor
  new=$(plain_sum)
  if [ -f "$SUM" ] && [ "$(cat "$SUM")" = "$new" ]; then echo "real option prices unchanged"; exit 0; fi
  tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -czf - "$DIR" \
    | openssl enc -aes-256-cbc -pbkdf2 -salt -pass env:VENDOR_DATA_KEY -out "$ENC"
  echo "$new" > "$SUM"
  echo "packed $DIR into $ENC"
fi
