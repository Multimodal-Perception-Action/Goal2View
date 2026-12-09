#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$(realpath ../clio-batch/site)" CUDA_VISIBLE_DEVICES=3
rt=/amax/lijingxuan/glmap-runtime/hovsg-reproduction-20261110/env/bin/python
"$rt" -u aligned_maps.py objects >logs/aligned-map-objects.log 2>&1 & a=$!
CUDA_VISIBLE_DEVICES= "$rt" -u aligned_maps.py clio >logs/aligned-map-clio.log 2>&1 & b=$!
python3 -u aligned_queue.py >logs/aligned-queue.log 2>&1 & c=$!
wait "$a";wait "$b";wait "$c"

