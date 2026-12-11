#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$d"
. ../official-run/runtime.sh
"$PY" -u entry.py pilot
while ! grep -q '^PASS full 1248' run.log; do
  if grep -q Traceback run.log; then exit 1; fi
  sleep 12
done
"$PY" -u readout.py full
"$PY" -u entry.py full

