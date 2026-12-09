#!/usr/bin/env bash
set -euo pipefail
C="$(cd "$(dirname "$0")" && pwd)"
cd "$C"
mkdir -p stopwatch/logs
exec 9>stopwatch/driver.lock
flock -n 9 || exit 0
PYBASE=/amax/lijingxuan/glmap-runtime/env/bin/python
"$PYBASE" stop_population.py
export VIS_GPU=4 STOP_GPU=7 STOP_POLICY_GPU=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for phase in pilot full; do
  for dataset in mp3d hssd; do
    mkdir -p "stopwatch/$dataset"
    if [[ "$phase" == full && ! -s "stopwatch/$dataset/stop-pilot-passed.json" ]]; then continue; fi
    if [[ -s "stopwatch/$dataset/$phase-metrics.json" ]]; then continue; fi
    log="stopwatch/logs/$dataset-$phase-$(date -u +%Y%m%dT%H%M%SZ).log"
    echo "START $(date -u) $dataset $phase $log"
    if bash ../mp3d-objectnav-transfer-v1/stage.sh "$C/native_stop_eval.py" "$dataset" "$phase" > "$log" 2>&1; then
      echo "PASS $(date -u) $dataset $phase"
    else
      echo "FAILED $(date -u) $dataset $phase ($(tail -1 "$log"))"
    fi
  done
done

