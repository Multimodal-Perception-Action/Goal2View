#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../../official-run/runtime.sh
N=/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier
Q=/amax/lijingxuan/glmap-runtime/hovsg-reproduction-20261110/env
export PYTHONPATH="$N/deps:$PYTHONPATH:$Q/lib/python3.9/site-packages"
export CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$N/torch"
unset GOOGLE_API_KEY GEMINI_API_KEY OPENAI_API_KEY http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY=localhost,127.0.0.1,::1
"$Q/bin/python" run_native.py "$@"
