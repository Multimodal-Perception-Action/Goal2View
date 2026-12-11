#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root=/amax/lijingxuan/glmap-runtime
export CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
unset PYTHONPATH LD_LIBRARY_PATH
if [[ "$1" = vlmaps ]];then
    v="$root/vlmaps-original-20261109"
    export PYTHONPATH="$v/repo:$v/vendor/CLIP:$v"
    exec "$v/env/bin/python" -u build_external.py vlmaps
fi
if [[ "$1" = clio ]];then
   mkdir -p clio-batch
   python3 clio_entry.py
   export CUDA_VISIBLE_DEVICES=
fi
export PYTHONPATH="$(realpath ../clio-batch/site)"
exec "$root/hovsg-reproduction-20261110/env/bin/python" -u build_external.py "$1"

