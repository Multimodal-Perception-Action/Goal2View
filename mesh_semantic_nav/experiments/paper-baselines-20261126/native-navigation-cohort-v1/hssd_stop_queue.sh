#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
C="$(pwd)"
export VIS_GPU=4 STOP_GPU=5 STOP_POLICY_GPU=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for phase in pilot full; do
  [[ "$phase" == "pilot" || -s "$C/stopwatch/hssd/stop-pilot-passed.json" ]] || exit 2
  log="$C/stopwatch/logs/hssd-$phase-local-$(date -u +%Y%m%dT%H%M%SZ).log"
  bash "$C/../mp3d-objectnav-transfer-v1/stage.sh" "$C/native_stop_eval.py" hssd "$phase" > "$log" 2>&1
done

