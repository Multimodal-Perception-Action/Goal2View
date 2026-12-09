#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
R=/amax/lijingxuan/glmap-runtime
W="$R/native-navigation-cohort-v1/openfrontier"
PY="$R/hovsg-reproduction-20261110/env/bin/python"
"$PY" -m pip install --disable-pip-version-check --retries 2 --timeout 80 --no-deps \
    -t "$W/deps" --upgrade google-auth google-genai eval_type_backport h11 click \
    anyio==4.9.0 exceptiongroup markupsafe 2>&1
bash audit_native.sh
