#!/usr/bin/env bash
# Sync local src/ + scripts/ to the server code dir. Re-run after any code edit.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
tar -czf code_sync.tar.gz src scripts
python -I - <<'EOF'
import sys
sys.path.insert(0, "scripts/remote")
import rssh
rssh.put("code_sync.tar.gz", "/data/egomotion/code_sync.tar.gz")
c = rssh.client()
_, so, se = c.exec_command(
    "cd /data/egomotion/code && tar xzf ../code_sync.tar.gz && rm ../code_sync.tar.gz "
    "&& find src scripts -name '*.py' -newer /data/egomotion/results/p3v3_5fold.log | wc -l")
print("files updated on server:", so.read().decode().strip())
err = se.read().decode()
if err:
    print(err, file=sys.stderr)
c.close()
EOF
rm -f code_sync.tar.gz
