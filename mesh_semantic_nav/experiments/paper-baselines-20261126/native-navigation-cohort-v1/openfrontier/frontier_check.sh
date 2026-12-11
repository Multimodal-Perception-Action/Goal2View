#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ../../official-run/runtime.sh
N=/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier
Q=/amax/lijingxuan/glmap-runtime/hovsg-reproduction-20261110/env
export PYTHONPATH="$N/deps:$PYTHONPATH:$Q/lib/python3.9/site-packages"
export CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$Q/bin/python" frontier_check.py
