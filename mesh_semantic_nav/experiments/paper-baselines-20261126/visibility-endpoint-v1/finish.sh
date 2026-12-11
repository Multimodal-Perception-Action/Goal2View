#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
source "$d/../official-run/runtime.sh"
cd "$d"
while ! grep -q '^GATE OK pilot 71' batch-val.log; do
  if grep -q Traceback batch-val.log; then exit 1; fi
  sleep 10
done
"$PY" results.py pilot
while ! grep -q '^GATE OK full 1248' batch-val.log; do
  if grep -q Traceback batch-val.log; then exit 1; fi
  sleep 12
done
"$PY" results.py val
"$PY" results.py other1177
"$PY" report.py
while [ "$(find blind/maps -name '*.json' 2>/dev/null | wc -l)" != 2 ]; do
  if grep -q Traceback blind-assets-2.log; then exit 2; fi
  sleep 10
done
"$PY" batch.py blind
"$PY" results.py blind
"$PY" report.py
echo COMPLETE
