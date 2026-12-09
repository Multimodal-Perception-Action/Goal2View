#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
R=/amax/lijingxuan/glmap-runtime
W="$R/native-navigation-cohort-v1/openfrontier"
PY="$R/hovsg-reproduction-20261110/env/bin/python"
"$PY" -m pip install --disable-pip-version-check --retries 2 --timeout 20 --no-deps \
    -t "$W/deps" pretrainedmodels==0.7.4 efficientnet-pytorch==0.7.1 timm==0.9.2 \
    google-auth pyasn1-modules pyasn1 rsa cachetools albucore==0.0.24 simsimd \
    stringzilla==3.12.6 flask httpx httpcore distro sniffio tenacity \
    annotated-types typing-inspection blinker itsdangerous werkzeug websockets==13.1 \
    httplib2 pydantic typing-extensions 2>&1
