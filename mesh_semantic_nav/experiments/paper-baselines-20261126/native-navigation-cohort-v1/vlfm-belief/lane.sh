#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
P=$(cd "$D/../.." && pwd)
source "$P/official-run/runtime.sh"
N="$R/native-navigation-cohort-v1/vlfm-belief"
H="$R/hovsg-reproduction-20261110/env/lib/python3.9/site-packages"
method=${1:?method necessary}
shift
export PYTHONPATH="$N/overlay:$N/sources/$method:$N/sources/frontier_exploration:$N/sources/depth_camera_filtering:$R/MobileSAM:$PYTHONPATH:$H"
if [ "${VLFM_ITM_SERVICE:-}" = 1 ]; then export PYTHONPATH="$N/vision:$PYTHONPATH"; fi
export N D P MPLCONFIGDIR="$N/mpl" TORCH_HOME="$N/torch" HF_HOME="$N/hf" HF_ENDPOINT=https://hf-mirror.com TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GROUNDING_DINO_PORT=36271 BLIP2ITM_PORT=36272 SAM_PORT=36273 YOLOV7_PORT=36274
export CUDA_VISIBLE_DEVICES=${NATIVE_DEVICE:-2}
cd "$N/sources/$method"
exec "$PY" -u "$@"
