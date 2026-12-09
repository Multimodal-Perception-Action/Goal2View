#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
W=/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier
while [ ! -s "$W/OpenFrontier-main/OpenGVLab/InternVL3-2B/model.safetensors" ]; do
    if ! pgrep -u "$(id -u)" -f '^python3 fast_public_weights.py$' >/dev/null; then
        echo "Range transfer stopped. Re-run python3 fast_public_weights.py to resume the saved ranges."
        exit 1
    fi
    sleep 8
done
exec bash validate_public_model.sh
