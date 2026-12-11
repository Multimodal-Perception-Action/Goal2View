#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
R=/amax/lijingxuan/glmap-runtime
N="$R/native-navigation-cohort-v1/openfrontier"
Q="$R/mesh-semantic-nav-20261112/env/bin/python"
python3 finish_public_stage.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$N/model-deps-py311" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
"$Q" selfcontained_model_probe.py
python3 artifact_state.py
