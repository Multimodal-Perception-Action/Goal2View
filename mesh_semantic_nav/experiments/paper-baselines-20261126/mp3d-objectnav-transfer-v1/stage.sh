#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ../official-run/runtime.sh
export PYTHONPATH="$E/visibility-endpoint-v1/ray-deps:$PYTHONPATH"
exec "$PY" -u "$@"

