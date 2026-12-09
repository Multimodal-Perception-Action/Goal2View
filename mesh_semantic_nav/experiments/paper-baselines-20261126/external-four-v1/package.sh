#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"$PY" compare.py
"$PY" report.py
mkdir -p evidence
sha256sum common.py objects.py vlmaps_maps.py hov_policy.py evaluate.py score.py compare.py run_cohort.py build.sh >evidence/adapter-sha256.txt
sha256sum ../frozen/freeze.json ../frozen/smoke-ids.txt ../frozen/policy-inputs.jsonl >evidence/inputs-sha256.txt
sha256sum "$R/vlmaps-original-20261109/repo/vlmaps/map/vlmap_builder.py" "$R/vlmaps-original-20261109/repo/vlmaps/utils/lseg_utils.py" "$R/vlmaps-original-20261109/repo/vlmaps/utils/clip_utils.py" "$R/hovsg-reproduction-20261110/repo/hovsg/graph/navigation_graph.py" vendor/concept-graphs-*/conceptgraph/slam/{mapping,utils,slam_classes}.py vendor/OVSG-*/ovsg/env/algo/notion.py >evidence/authors-sha256.txt
tar -czf trajectories.tar.gz.tmp runs
mv trajectories.tar.gz.tmp trajectories.tar.gz
tar -czf readout.tar.gz.tmp results evidence PROTOCOL.md
mv readout.tar.gz.tmp readout.tar.gz
sha256sum trajectories.tar.gz readout.tar.gz >archive-sha256.txt
cat archive-sha256.txt
