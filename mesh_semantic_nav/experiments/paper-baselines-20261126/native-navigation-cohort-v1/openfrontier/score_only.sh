#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ../../official-run/runtime.sh
for data in hssd mp3d; do
    for phase in pilot full; do
        "$PY" score_native.py "$data" "$phase"
    done
done
