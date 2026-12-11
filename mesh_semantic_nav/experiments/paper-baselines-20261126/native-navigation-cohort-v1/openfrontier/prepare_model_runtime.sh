#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
R=/amax/lijingxuan/glmap-runtime
Q="$R/mesh-semantic-nav-20261112/env/bin/python"
N="$R/native-navigation-cohort-v1/openfrontier"
export CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$N/model-deps-py311"
"$Q" -m pip install --disable-pip-version-check --retries 3 --timeout 45 \
  --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple -t "$N/model-deps-py311" \
  iopath==0.1.10 portalocker timm==1.0.17 ftfy==6.1.1 \
  pycocotools decord 2>&1
export PYTHONPATH="$N/model-deps-py311"
"$Q" model_env_probe.py >logs/model-env-ready.json 2>logs/model-env-ready.stderr
