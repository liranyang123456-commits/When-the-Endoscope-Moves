#!/usr/bin/env bash
# Back up /data/egomotion (our folder on the shared GPU pod) to a local disk, one part at a time.
# Each part: server-side SHA-256 manifest -> tar stream (pull_tar.py) -> extract + per-file check (verify_backup.py).
# Parts run in order of importance and are skipped when <part>.done exists, so the script can be re-run after a break.
# Usage: bash scripts/remote/backup_server.sh /h/egoMotion_server_backup_20261226
set -u
cd "$(dirname "$0")/../.."
B=${1:?backup dir}; mkdir -p "$B/_tar" "$B/egomotion"
W=$(cygpath -m "$B")
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
E=/data/egomotion
# name | server root | comma-separated paths | local dest (relative to $B) | excludes (space-separated)
PARTS=(
  "p1_code|$E|code,code_v5,code_v6,docs,paper,README.md,DATASETS.md,run_5fold.sh,code_bundle.tar.gz|egomotion|"
  "p2_data_small|$E/data|pretrained,cholect50,inst_crops,raw/cholect45,raw/cholect50_voxel51,raw/cholect50_hf,raw/maps.txt,raw/jobs.tsv,raw/dl_retry.sh,raw/fetch_one.sh,raw/voxel51_to_cholect50.py,raw/cholec80.zip|egomotion/data|raw/cholect50_hf/data frames*.npy"
  "p3_results|$E|results|egomotion|"
  "p4_wheels|$E|wheels|egomotion|"
  "p5_cholect50_frames|$E/data/raw/cholect50_hf|data|egomotion/data/raw/cholect50_hf|"
  "p6_frames448|$E/data/raw/cholect50_hf|frames448.npy,frames448.index.csv|egomotion/data/raw/cholect50_hf|"
  "p7_frames240|$E/data/raw/cholect50_hf|frames240.npy,frames240.index.csv|egomotion/data/raw/cholect50_hf|"
)
for spec in "${PARTS[@]}"; do
  IFS='|' read -r name root paths dest excl <<< "$spec"
  [ -f "$B/_tar/$name.done" ] && { echo "skip $name (done)"; continue; }
  ex=(); for e in $excl; do ex+=(--exclude "$e"); done
  ok=0
  for try in 1 2 3; do
    echo "== $name try $try $(date '+%F %T')"
    python scripts/remote/pull_tar.py --manifest "$root" "$paths" "$W/_tar/$name.sha256" "${ex[@]}" || { sleep 60; continue; }
    python scripts/remote/pull_tar.py "$root" "$paths" "$W/_tar/$name.tar" "${ex[@]}" || { sleep 60; continue; }
    if python -I scripts/remote/verify_backup.py "$W/_tar/$name.tar" "$W/_tar/$name.sha256" "$W/$dest" --delete-tar; then
      ok=1; date '+%F %T' > "$B/_tar/$name.done"; break
    fi
    sleep 60
  done
  [ $ok = 1 ] || echo "PART_FAILED $name"
done
echo "BACKUP_FINISHED $(date '+%F %T')"; ls "$B/_tar"
