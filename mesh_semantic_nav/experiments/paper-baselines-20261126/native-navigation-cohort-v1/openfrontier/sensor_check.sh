#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ../../official-run/runtime.sh
export CUDA_VISIBLE_DEVICES=5
for dataset in mp3d hssd; do
    "$PY" cohort_io.py "$dataset" >"logs/sensor-preflight-$dataset.log" 2>&1 || echo "$dataset reset failed"
done
