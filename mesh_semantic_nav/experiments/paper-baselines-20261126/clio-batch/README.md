# Clio-batch on 106

This directory contains the authors' [Clio](https://github.com/MIT-SPARK/Clio/tree/f912b7c08fb0e029d80fd6b05eccee5009199ce4) run and a separate HSSD known-mesh adaptation. All writes are isolated under `/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126/clio-batch/`.

## Author-graph smoke test

The authors' Office trial 0 `open_fine` input has SHA-256 `24fec3b3fb95d78a58b70d6e777b0ece3a167aac50184b2a75de438b9a6674ab`. The original implementation loaded its 1,722 segments, merged them into 124 groups, and retained 65 objects at the authors' threshold of 0.2601. The output was saved to `office/smoke-v1/clio-dsg.json` and reloaded with all 1,722 segment nodes and 65 object nodes. Full wall time was 126.99 seconds on CPU, with maximum RSS 8,659,796 KiB. The original Python tests passed (13/13).

The six HSSD category prompts replace the authors' original Office tasks. The Office ablation YAML uses `open_fine_ps`; the accessible Office input for this smoke was `open_fine`. No Office benchmark scores are inferred. `office-smoke-v1-result.json`, `office-smoke-v1.log`, and `official-tests-b.log` contain the evidence.

The isolated overlay uses Spark-DSG `a8ca9ff3d94394545c68a0c0256fb1e16acb4a83` (Clio tag), pybind11 `65f4266cefc48401fadd4623f5af430359a6866d`, Objectron `c06a65165a18396e1e00091981fd1652875c97b5`, and the existing HOV-SG Python 3.9 environment (PyTorch 2.5.0, Open3D 0.18). A missing standard `<cstdint>` include was added in the temporary Spark build directory for GCC. The OpenCLIP ViT-H/14 checkpoint SHA-256 `9a78ef8e8c73fd0df621682e7a8e8eb36c6916cb3c16b291a082ecd52ab79cc4` matches the official [LAION file index](https://huggingface.co/api/models/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/tree/main) entry for `open_clip_pytorch_model.bin` (3,944,692,325 bytes); the retrieved index is in `deps/clip-hub-file-index.json`.

## HSSD adaptation

1. `check_hssd_inputs.py` checks the frozen public policy-input files and inventories the two genuine HSSD GLBs. The scorer's ground-truth positions are never opened during mapping.
2. `sample_views.py` builds the original Habitat 0.2.5 navigation mesh with static furniture, robot height 0.88 m and radius 0.18 m. For each scene it samples 256 navigable points with seed 119, then selects the most central sampled point and three farthest points. The saved four positions have four fixed camera headings each.
3. `render_mapping_views.py` uses the shared deterministic CPU renderer and actual GLB geometry/materials. Each of 16 views per scene contains registered 160-by-120 RGB, optical-axis depth in metres, intrinsics, a Habitat Y-up camera-to-world matrix, and **oracle per-pixel source instance identity**. This adaptation uses no object names, class labels, test starts, or scoring points during coverage selection or image encoding.
4. `hssd_clio.py` processes up to two largest visible crops for each instance (at least 64 pixels). ViT-H/14 computes visual features. Surface triangles are backprojected only from adjacent pixels of the same visible mask with at most 8 cm depth spread. The resulting segment features and triangular geometry go into a real Spark DSG. Upstream `cluster_3d` runs with ViT-H/14, correlation threshold 0.2601, `delta=1e-5`, and no extra dilation. The open-fine graph supplies no initial neighbor edges, so the upstream zero-edge branch generates AABB overlap edges. Its legacy `min/max` interface is adapted to equivalent centre ± half-extent from the pinned Spark binding.
5. Map queries use real cosine similarities with the six fixed category names. Footprints are the observed surface triangles of each retained object's actual segment members, preserving their common world coordinates. `semantic_maps/` uses the original dual-map controller interface. The controller, stop criterion and official Habitat success/SPL scoring are shared. The experiment does not evaluate the original Clio sensor-to-segment frontend. Category recall depends on the 16 fixed mapping views, image features and instance-mask prior. The dual map uses full Mesh instance categories and HSSD's official policy observes egocentric sensors at execution, so comparisons across these three inputs are system comparisons.
6. `run_paired_navigation.sh single` first runs one frozen episode, then `run_paired_navigation.sh pilot` runs all 12. The wrapper verifies the shared evaluator's SHA-256 and redirects its result root. The raw logger's `method=dual` denotes the shared controller. The independent directory, map bytes and audit label identify Clio-derived input. `score_pilot.py` checks all task keys, actual starts, stop conditions, trajectories, success and SPL.

## Twelve frozen HSSD episodes

| HSSD scene | Registered views | RGB crops / observed instances | Retained Clio objects | Hits | First-action STOP | Episodes with actual movement | SPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| 102816036 | 16 | 52 / 42 | 0 | 0/6 | 6 | 0 | 0 |
| 106879080_174887211 | 16 | 83 / 67 | 8 | 1/6 | 4 | 2 | 0.10007 |
| Combined | 32 | 135 / 109 | 8 | 1/12 | 10 | 2 | 0.05004 |

SR is 8.33% on the twelve episodes. In the second scene, five Clio objects were classified as potted plants and three as chairs. One of the five plant objects merged a bed fragment with a plant. The two episodes with motion were 0 and 19. Episode 0 stopped 0.773 m from the closest official reference viewpoint. Episode 19 stopped 0.029 m away, satisfying the original success criterion. The sparse-view frontend, canonical threshold, ground-truth instance masks and shared planner all define this particular system. The local evidence files are `hssd-pilot-summary.json`, `coverage-audit.json`, and `hssd-episode-records/`.

## Full validation run

`full_queue.py` reads 42 scene groups from the frozen policy-input file and waits for per-scene asset hash verification under `../full-data-v1/ready/`. It calls `run_full_scene.sh` for one scene at a time, stores full trajectories in `hssd-nav-v1/official-run/paired-v1/full/dual/` and checks all 1,248 episode IDs across the complete run. The controller can reuse a completed episode; it writes new episodes atomically. The queue skips validated work when restarted. See `hssd-full-queue-v1/status.json` and its scene logs on 106. The four positions, sixteen frames, six prompts, author threshold, byte-identical scoring script and controller are fixed from the pilot.

## Undefined native SPL and full cohort

`coverage_queue.py` follows the main protocol's independent `official-run/input-audit/<scene>/benchmark-static.json` files. It sends the full finite-distance remainder and the flagged invalid-distance episodes through the pinned upstream `finish_valid.py` and `undefined_episodes.py`, respectively. The latter actually executes the same controller and records native success, SPL, actions, positions and final distance. Both branches use byte-verified copies of the Clio maps, the shared scene-specific native assets and a separate `hssd-audit-v1/` output root. Missing distance and SPL values remain JSON null.

The authoritative coverage view is `hssd-audit-v1/coverage/coverage-status.json` with the 1,248-row register `all-original-episodes.csv`. Native success over all episodes is available when coverage is complete. A mean over episodes with defined native SPL is labeled with its own denominator. If any native SPL remains undefined, an all-episode numerical SPL stays null. Until completion the register explicitly marks pending cases. Ordinary records and replayed records are deduplicated by episode key and checked for matching actions, poses and scores when both exist.
