#!/usr/bin/env bash
# Sync local paper + docs to the server for other agents. Re-run any time.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
tar -czf paper_sync.tar.gz paper/ docs/ DATASETS.md README.md
python -I - <<'EOF'
import sys
sys.path.insert(0, "scripts/remote")
import rssh
rssh.put("paper_sync.tar.gz", "/data/egomotion/paper_sync.tar.gz")
c = rssh.client()
si, so, se = c.exec_command(
    "cd /data/egomotion && tar xzf paper_sync.tar.gz && rm paper_sync.tar.gz "
    "&& find paper docs -type f -newer /data/egomotion/venv -printf '%T@ %p\\n' "
    "| sort -rn | head -5")
print(so.read().decode())
c.close()
print("synced.")
EOF
rm -f paper_sync.tar.gz
