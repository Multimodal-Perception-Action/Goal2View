#!/usr/bin/env bash
set -eu
method="$1"
split="$2"
here="$(cd "$(dirname "$0")" && pwd)"
r=/amax/lijingxuan/glmap-runtime
cd "$here"
unset PYTHONPATH LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
if [ "$method" = vlmaps ]; then
    v="$r/vlmaps-original-20261109"
    export PYTHONPATH="$v/repo:$v/vendor/CLIP:$v"
    exec "$v/env/bin/python" -u vlmaps_maps.py "$split"
fi
h="$r/hovsg-reproduction-20261110"
export PYTHONPATH="$here/../clio-batch/site"
exec "$h/env/bin/python" -u objects.py "$method" "$split"
