#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
method=$1
scene=$2
export CUDA_VISIBLE_DEVICES=$3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH LD_LIBRARY_PATH
root=/amax/lijingxuan/glmap-runtime
w="$root/mp3d-objectnav-dense-rgbd-v1"
mkdir -p "$w/map-locks"
exec 8>>"$w/map-locks/$method-$scene.lock"
flock 8
if [[ "$method" == objects && -s "$w/maps/ovsg/$scene.json" && -s "$w/maps/conceptgraphs/$scene.json" ]];then exit 0;fi
if [[ "$method" == vlmaps && -s "$w/maps/vlmaps/$scene.json" ]];then exit 0;fi
if [[ "$method" == clio && -s "$w/clio-out/$scene/result.json" ]];then exit 0;fi
if [[ "$method" == vlmaps ]];then
  v="$root/vlmaps-original-20261109"
  export PYTHONPATH="$v/repo:$v/vendor/CLIP:$v"
  exec "$v/env/bin/python" -u model_maps.py "$method" "$scene"
fi
export PYTHONPATH="$(realpath ../../clio-batch/site)"
h="$root/hovsg-reproduction-20261110"
if [[ "$method" == clio ]];then
  export CUDA_VISIBLE_DEVICES=
  exec "$h/env/bin/python" -u ../clio-batch/hssd_clio.py "$w/frames" "$h/checkpoints/laion2b_s32b_b79k.bin" "$w/clio-out" "$scene"
fi
exec "$h/env/bin/python" -u model_maps.py "$method" "$scene"

