#!/usr/bin/env bash
# Run one verified HSSD scene with the frozen protocol. Native map and per-episode outputs
# are reused. Do not invoke concurrently on the same scene.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$here")
scene=${1:?usage: run_full_scene.sh SCENE_ID VERIFIED_HABITAT_ASSET_DIR}
assets=$(realpath "${2:?missing Habitat asset directory}")
release=/storage/users/lijingxuan/mesh-semantic-nav/datasets/navigation-benchmarks-20261125/hssd
weights=/amax/lijingxuan/glmap-runtime/hovsg-reproduction-20261110/checkpoints/laion2b_s32b_b79k.bin
clio_py=/amax/lijingxuan/glmap-runtime/hovsg-reproduction-20261110/env/bin/python
render_py=/amax/lijingxuan/glmap-runtime/ovo-reproduction-20261110/env/bin/python
cd "$here"
[[ "$scene" =~ ^[0-9]+(_[0-9]+)?$ ]]
mkdir -p "$here/hssd-full-queue-v1/locks"
exec 8>>"$here/hssd-full-queue-v1/locks/$scene.lock"
flock 8
[[ -f "$assets/scenes/$scene.scene_instance.json" && -f "$release/assembled/scenes/$scene.glb" ]]
printf '%s  %s\n' 465f1151d2790ddbe2fca5e073aa75d623b11e2e4b145070d53bfacbfbb51091 "$repo/official-run/paired_eval.py" | sha256sum --check
if [[ ! -s "hssd-views/$scene.json" || ! -s "hssd-views/$scene.navmesh" ]]; then
  (
    source "$repo/official-run/runtime.sh"
    "$PY" -u sample_views.py "$assets" hssd-views "$scene"
  )
fi
if [[ ! -s "hssd-frames-v1/$scene/manifest.json" ]]; then
  mkdir -p hssd-frames-v1
  staging=$(mktemp -d "$here/hssd-frames-v1/replay-$scene-XXXXXXXX")
  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$render_py" -u render_mapping_views.py "$release/assembled/scenes" hssd-views "$staging" "$scene"
  # Preserve an incomplete previous run when recovering after interruption.
  if [[ -e "hssd-frames-v1/$scene" ]]; then mv "hssd-frames-v1/$scene" "$staging/interrupted-before-replay"; fi
  mv "$staging/$scene" "hssd-frames-v1/$scene"
fi
if [[ ! -s "hssd-graph-v1/$scene/result.json" ]]; then
  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$clio_py" -u hssd_clio.py hssd-frames-v1 "$weights" hssd-graph-v1 "$scene"
fi
[[ -s "hssd-graph-v1/semantic_maps/$scene.json" && -s "hssd-graph-v1/semantic_maps/$scene.npz" ]]
(
  source "$repo/official-run/runtime.sh"
  export E="$here/hssd-nav-v1"
  mkdir -p "$E/frozen"
  for file in freeze.json smoke-ids.txt; do
    if [[ ! -e "$E/frozen/$file" ]]; then cp "$repo/frozen/$file" "$E/frozen/$file"; fi
    cmp "$repo/frozen/$file" "$E/frozen/$file"
  done
  "$PY" "$repo/official-run/paired_eval.py" --method dual --split full --scene "$scene" --gpu 1 \
    --maps "$here/hssd-graph-v1/semantic_maps" --assets "$assets"
)
