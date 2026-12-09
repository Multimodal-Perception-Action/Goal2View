#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
R=/amax/lijingxuan/glmap-runtime
N="$R/native-navigation-cohort-v1/openfrontier"
Q="$R/mesh-semantic-nav-20261112/env/bin/python"
export CUDA_VISIBLE_DEVICES=5 PYTHONPATH="$N/model-deps-py311"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_PROXY=127.0.0.1,localhost,::1
unset GOOGLE_API_KEY GEMINI_API_KEY OPENAI_API_KEY http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
exec "$Q" local_server.py "$@"
