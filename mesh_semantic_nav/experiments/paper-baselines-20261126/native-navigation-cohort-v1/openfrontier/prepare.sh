#!/usr/bin/env bash
set -u
D=$(dirname "$(realpath "$0")")
R=/amax/lijingxuan/glmap-runtime
W="$R/native-navigation-cohort-v1/openfrontier"
P="$R/hovsg-reproduction-20261110/env/bin/python"
mkdir -p "$W/deps" "$W/src"
"$P" "$D/audit_resources.py" >"$D/logs/resource-audit.log" 2>&1 &
(
 curl -fsSL --retry 2 --connect-timeout 10 --max-time 500 https://codeload.github.com/ethz-asl/wavemap/tar.gz/refs/heads/main -o "$W/src/wavemap.tar.gz" &&
 tar -xzf "$W/src/wavemap.tar.gz" -C "$W/src" &&
 CMAKE_POLICY_VERSION_MINIMUM=3.5 CMAKE_BUILD_PARALLEL_LEVEL=3 "$P" -m pip install --no-deps -t "$W/deps" "$W/src/wavemap-main/library/python"
) >"$D/logs/pywavemap.log" 2>&1 &
"$P" -m pip install --disable-pip-version-check --retries 2 --timeout 25 -t "$W/deps" --no-deps segmentation-models-pytorch==0.3.3 albumentations==2.0.6 google-genai hdbscan >"$D/logs/packages.log" 2>&1 &
wait
