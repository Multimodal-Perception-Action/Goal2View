#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
R=/amax/lijingxuan/glmap-runtime
export CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$R/mesh-semantic-nav-20261112/env/bin/python" model_env_probe.py >logs/model-env-mesh.json 2>logs/model-env-mesh.stderr &
"$R/hsgm-official033-20261110/env/bin/python" model_env_probe.py >logs/model-env-hsgm.json 2>logs/model-env-hsgm.stderr &
wait
