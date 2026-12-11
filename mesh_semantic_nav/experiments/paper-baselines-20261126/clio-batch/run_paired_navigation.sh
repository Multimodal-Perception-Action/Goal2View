#!/usr/bin/env bash
# The official scorer writes under E. Reuse the original inputs and redirect the entire
# output root to a separate directory so pre-existing dual/official scores cannot be touched.
set -e
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/official-run/runtime.sh"
here="$repo/clio-batch"
export E="$here/hssd-nav-v1"
scenes=(102816036 106879080_174887211)
printf '%s  %s\n' 465f1151d2790ddbe2fca5e073aa75d623b11e2e4b145070d53bfacbfbb51091 "$repo/official-run/paired_eval.py" | sha256sum --check
mkdir -p "$E/frozen"
for name in freeze.json smoke-ids.txt; do
    if [[ ! -e "$E/frozen/$name" ]]; then cp "$repo/frozen/$name" "$E/frozen/$name"; fi
    cmp "$repo/frozen/$name" "$E/frozen/$name"
done
args=(--method dual --split pilot --gpu 1 --assets "$repo/pilot-data/scene_datasets/hssd-hab" --maps "$here/hssd-graph-v1/semantic_maps")
if [[ "${1:-}" == "single" ]]; then
    "$PY" "$repo/official-run/paired_eval.py" "${args[@]}" --scene "${scenes[0]}" --only 24
elif [[ "${1:-}" == "pilot" ]]; then
    for scene in "${scenes[@]}"; do
        "$PY" "$repo/official-run/paired_eval.py" "${args[@]}" --scene "$scene"
    done
else
    echo 'Choose single or pilot' >&2
    exit 2
fi
