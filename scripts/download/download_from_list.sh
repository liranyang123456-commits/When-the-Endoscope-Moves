#!/usr/bin/env bash
# Download a list of URLs (one per line, '#' comments allowed) into a target dir.
# Resumable: re-running skips files already fully downloaded (uses curl -C -).
# Usage: bash download_from_list.sh <url_list_file> <target_dir>
set -euo pipefail

list_file="${1:?usage: download_from_list.sh <url_list_file> <target_dir>}"
target_dir="${2:?usage: download_from_list.sh <url_list_file> <target_dir>}"

mkdir -p "$target_dir"

while IFS= read -r url; do
  case "$url" in ''|\#*) continue ;; esac
  fname="${url%%\?*}"          # strip query string
  fname="${fname##*/}"         # basename
  out="$target_dir/$fname"
  if [[ -s "$out" ]]; then
    echo "[skip] $fname exists, resuming/checking..."
  fi
  echo "[get ] $url"
  curl -L -C - --retry 5 --retry-delay 10 -o "$out" "$url"
done < "$list_file"

echo "done. verify with: python scripts/verify_cholect.py --root $target_dir (cholect family)"
