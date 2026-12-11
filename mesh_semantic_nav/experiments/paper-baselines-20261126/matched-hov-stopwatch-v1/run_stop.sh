#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$d"
exec 9>stop-queue.lock
flock -n 9 || exit 2
. ../official-run/runtime.sh
while ! grep -q '^VERIFIED BOTH MODELS' weights2.log || ! grep -q '^2.14.1' env-ranged.log; do
  if grep -q '^Traceback' weights2.log || grep -q '^Traceback' env-ranged.log; then
    echo "Setup exited with error; inspect weights2.log and env-ranged.log"; exit 3
  fi
  sleep 15
done
gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr | head -1)
export STOP_GPU=${gpu%%,*}
gpu_free=${gpu#*,}
if [ "$gpu_free" -lt 22000 ]; then echo "Insufficient free memory for a single real model pilot: $gpu"; exit 4; fi
export VIS_GPU=$STOP_GPU
export PYTHONUNBUFFERED=1
cd "$L"
"$PY" "$d/stop_eval.py" pilot
"$PY" "$d/stop_eval.py" full

