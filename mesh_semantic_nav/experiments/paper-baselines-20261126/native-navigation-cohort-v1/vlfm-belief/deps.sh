#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$D/../.." && pwd)
source "$E/official-run/runtime.sh"
N="$R/native-navigation-cohort-v1/vlfm-belief"
mkdir -p "$N/overlay" "$N/vision" "$N/pip-cache" "$D/logs"
export PIP_CACHE_DIR="$N/pip-cache"
"$PY" -m pip install --no-deps --target "$N/overlay" --retries 2 --timeout 15 --index-url https://pypi.org/simple webdataset==0.1.40
"$PY" -m pip install --no-deps --target "$N/vision" --retries 2 --timeout 15 --index-url https://pypi.org/simple salesforce-lavis==1.0.2 transformers==4.26.0 tokenizers==0.13.3 timm==0.4.12 fairscale==0.4.13 ftfy iopath contexttimer opendatasets decord omegaconf sentencepiece python-magic
