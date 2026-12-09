#!/usr/bin/env bash
# Only build dependencies and test imports on CPU. A separate explicit GPU run
# remains necessary to confirm semantic recognition on the recorded views.
set -euo pipefail
cd /storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126/dovsg-prep
source ./dovsg-runtime.sh
export CUDA_VISIBLE_DEVICES='' MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2
export PIP_CACHE_DIR="$DOVSG_W/pip-cache" TMPDIR="$DOVSG_W/tmp"
mkdir -p "$DOVSG_W/pydeps" "$TMPDIR" "$TORCH_HOME/hub/checkpoints"
stage() {
  "$DOVSG_PY" -c 'import json,sys,time,pathlib,os;path=pathlib.Path(os.environ["DOVSG_E"])/"cpu-prepare-status.json";p=path.with_suffix(".tmp");p.write_text(json.dumps(dict(stage=sys.argv[1],updated=time.time(),gpu_enabled=False)));p.replace(path)' "$1"
}
trap 'stage "failed_at_line_${LINENO}"' ERR
stage waiting_for_sources
for ((i=0;i<120;i++)); do
  if test -f "$DOVSG_W/pinned-source/pytorch3d/.source-commit" && test -f "$DOVSG_W/pinned-source/segment-anything-2/.source-commit" && test -f "$DOVSG_W/pinned-source/LightGlue/.source-commit"; then break; fi
  sleep 15
done
for src in pytorch3d segment-anything-2 LightGlue recognize-anything GroundingDINO; do test -f "$DOVSG_W/pinned-source/$src/.source-commit"; done
stage python_dependencies
"$DOVSG_PY" -m pip install --disable-pip-version-check --no-index --find-links "$DOVSG_W/py-wheels" --no-deps --no-build-isolation --target "$DOVSG_W/pydeps" -r "$DOVSG_E/cpu-requirements.txt"
stage pytorch3d_cpu_build
if ! "$DOVSG_PY" -c 'from pytorch3d.ops import box3d_overlap'; then
  "$DOVSG_PY" -m pip install --disable-pip-version-check --no-index --no-deps --no-build-isolation --target "$DOVSG_W/pydeps" "$DOVSG_W/pinned-source/pytorch3d"
fi
stage native_imports
cd "$DOVSG_W"
"$DOVSG_PY" - <<'PY'
import importlib, json, pathlib, os
names=["ram","sam2","groundingdino","open_clip","pytorch3d.ops","faiss","lightglue","alphashape","graphviz",
       "dovsg.memory.ram_groundingdino_sam2_clip_semantic_memory",
       "dovsg.memory.instances.instance_process","dovsg.memory.scene_graph.scene_graph_processer"]
status={}
for name in names:
    try:
        importlib.import_module(name)
        status[name]={"ok":True}
    except Exception as e:
        status[name]={"ok":False,"error":repr(e)}
out=pathlib.Path(os.environ["DOVSG_E"])/"native-imports.json"
out.write_text(json.dumps(status,indent=2))
print(out.read_text(),flush=True)
if any(not item["ok"] for item in status.values()):raise SystemExit(1)
PY
cd "$DOVSG_E"
stage imports_passed_weights_and_gpu_evaluation_separate
