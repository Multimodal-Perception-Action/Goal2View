#!/usr/bin/env bash
# Use the exact original validator. All outputs have a DovSG-specific root.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$here")
source "$repo/official-run/runtime.sh"
export E="$here/hssd-nav-v1"
scene=${1:?}
split=${2:?}
[[ "$scene" =~ ^[0-9]+(_[0-9]+)?$ ]]
mkdir -p "$E/frozen"
for name in freeze.json smoke-ids.txt; do
    if [[ ! -s "$E/frozen/$name" ]]; then cp "$repo/frozen/$name" "$E/frozen/$name"; fi
    cmp "$E/frozen/$name" "$repo/frozen/$name"
done
printf '%s  %s\n' 465f1151d2790ddbe2fca5e073aa75d623b11e2e4b145070d53bfacbfbb51091 "$repo/official-run/paired_eval.py" | sha256sum --check
runner="$repo/official-run/paired_eval.py"
if [[ "$split" == pilot ]]; then
    assets="$repo/pilot-data/scene_datasets/hssd-hab"
elif [[ "$split" == full ]]; then
    assets="$repo/full-data-v1/scene_datasets/hssd-hab"
    prior="$repo/official-run/input-audit/$scene/benchmark-static.json"
    # The parent's frozen protocol excludes undefined pre-action geodesics
    # from finite SPL, with explicit scene-level coverage reporting.
    if [[ -s "$prior" ]]; then
        mkdir -p "$E/official-run/input-audit/$scene"
        cp "$prior" "$E/official-run/input-audit/$scene/benchmark-static.json"
        runner="$repo/official-run/finish_valid.py"
    fi
else
    exit 2
fi
unset CUDA_VISIBLE_DEVICES
"$PY" -u "$runner" --split "$split" --method dual --scene "$scene" --gpu 1 \
    --assets "$assets" --maps "$E/semantic_maps"
