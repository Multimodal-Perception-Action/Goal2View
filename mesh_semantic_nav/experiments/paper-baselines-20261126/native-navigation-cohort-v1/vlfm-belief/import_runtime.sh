#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
P=$(cd "$D/../.." && pwd)
source "$P/official-run/runtime.sh"
N="$R/native-navigation-cohort-v1/vlfm-belief"
export PIP_CACHE_DIR="$N/pip-cache"
"$PY" -m pip install --disable-pip-version-check --no-deps --target "$N/vision" --index-url https://pypi.org/simple portalocker pycocoevalcap omegaconf==2.3.0 nltk plotly kaggle==1.6.17 rsa python-slugify anytree
VLFM_ITM_SERVICE=1 bash "$D/lane.sh" VLFM "$D/vision_probe.py" lavis.models
