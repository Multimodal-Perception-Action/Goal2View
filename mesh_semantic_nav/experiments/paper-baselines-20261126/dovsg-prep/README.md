# DovSG on HSSD: paired geometry-update smoke test

Two real HSSD assembled meshes were rendered on server 106 and the published DovSG geometry update executed on CPU. This tests the first two data-processing stages of `Controller.update_scene()`. A complete DovSG graph, language policy and 12-episode navigation score are still pending.

## Frozen inputs and provenance

- Upstream source: [BJHYZJ/DovSG @ b355987](https://github.com/BJHYZJ/DovSG/tree/b355987a1ca586f7756f025820fddc24166d75af). The SHA-256 of the source ZIP is `ec9b1574bcafcca59c4a9ab6d6e8fb129d592fe75b87682d9f1ffeceb2f4d27d`. The runner checks individual source hashes before executing the published functions.
- `render_pairs.py` reads unmodified HSSD assembled GLBs, their embedded mesh/material/instance transforms, HSSD's instance-category table, and the frozen policy starts. It uses the camera at 1.1 m above a start, tests four cardinal turns in order and accepts the first view with a chair occupying at least 64 pixels. Within that view it removes the most visible chair (node ID breaks ties). Selection uses only source geometry. The accompanying unchanged control replays exactly the same view on the original mesh.
- `observations/<scene>/observations.npz` supplies registered 160 × 120 RGB-D, intrinsics and camera-to-world pose. RGB is unlit base color, depth is optical-axis distance in metres, and the glTF world is Y-up. The deterministic Open3D renderer is independent of Habitat rendering. `scorer-only.npz` contains the restricted reference mask. Prediction is saved before the scorer reads this file. Each event manifest records the input digests.
- These interventions are custom, renderer-controlled HSSD scene changes tied to two frozen starts. The official 12 ObjectNav episodes have their own targets and termination rules.

## Components actually executed

`run_geometry_stage.py` uses an AST loader to execute verified, unmodified definitions from the upstream `ViewDataset` and `Controller`. This isolates geometry from the imports for real robot control, manipulation and GPU semantic perception. The source methods used are `project_point_to_pixel`, `find_need_to_delete_indexes` and `update_view_dataset`. The native loader builds a 1 cm voxel memory from the pre-event RGB-D, including its outlier filtering. Two copies of the initial memory independently receive the unchanged and chair-removed registered observations. In the native observation folder the initial color is stored as high-quality JPEG, as required by its reader.

| Scene / frozen start | Previous voxels | Old, visible chair voxels with valid newly exposed depth | Of those flagged for deletion upon removal | All proposed deletions after removal | Proposed deletions in unchanged control |
|---|---:|---:|---:|---:|---:|
| 102816036 / 25 | 16,374 | 419 | 396 | 1,434 | 1,046 |
| 106879080_174887211 / 24 | 11,434 | 102 | 102 | 1,792 | 1,689 |

The reference requires source-chair pixels, valid new depth and at least 2 cm of disocclusion. It omits changes outside this support. A deletion proposal is an intermediate update: an ensuing observation can immediately reinsert that voxel. The unchanged control therefore measures voxel churn, not confirmed semantic false positives. A single invocation per condition provides a functional check only. No API calls or GPU processes were used.

## Reproduce on 106

```bash
cd /storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126/dovsg-prep
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/amax/lijingxuan/glmap-runtime/ovo-reproduction-20261110/env/bin/python
release=/storage/users/lijingxuan/mesh-semantic-nav/datasets/navigation-benchmarks-20261125
"$py" render_pairs.py "$release" ../frozen observations-replay
"$py" run_geometry_stage.py official observations-replay geometry-replay
```

The original read-only input assets remain in the dataset release. The first verified replay remains in `observations/` and `geometry-test/` on 106. The server directory `official/` contains copies of the relevant source and documentation. Locally the same pristine source is under `source/DovSG-b355987a1ca586f7756f025820fddc24166d75af/`. The synchronized summary is `result.json`.

## Same-observation semantic comparison

1. Frozen multiview input is available under `multiview-v1/<scene>/` on 106. Per scene it contains five 640 × 480 initial views from distinct camera centres, followed by two further camera centres for each unchanged/removal condition. The camera offsets were fixed independently of the perception results and checked against source-mesh intersections. All five initial views see the target chair in both scenes. The raw source-pixel ranges are 4,392–9,369 and 2,271–2,798. Predicted associations must still be verified. The manifest records individual RGB-D hashes and a proper Y-up → Z-up transformation. Source labels and instance membership are used only for event generation and scoring. The methods receive registered RGB-D, intrinsics and poses. This is a controlled static camera rig; it has no mobile-robot trajectories.
2. Initialize DovSG's published semantic memory and instance graph with its specified perception models. Verify the checkpoints, multiple-view instance association, semantically identified target and rigid transform on a single scene before expanding. Use the actual upstream `get_lightglue_features`, `update_instance_objects`, and `update_scene_graph` through `update_scene`; these stages have not been run here.
3. Compare instance persistence/removal, incorrect semantic deletions on unchanged controls, graph edges renewed, update latency with warm-up, and memory with the dual-map adapter on the identical evidence. Match predictions to scorer-only source instance geometry offline. Report instances missed before the intervention separately. A shared-controller ObjectNav adapter can later report SR/SPL under the frozen endpoint, STOP and step-limit rules; its results must identify the DovSG graph adapter and its input conditions.

## Semantic-stage preparation on 106

`run_semantic_replay.py --prepare-only` verified each frame hash and wrote both native recorder trees to `semantic-run/<scene>/recorder/`. Initial instance fusion in the official `InstanceProcess.get_instances` needs at least 3 detections and 10 voxels; updates use 2 detections. The new data supply enough different viewpoints to test this, with model detection still pending. The default runner calls the original semantic-memory front end, instance association, graph builder, LightGlue and `update_scene`. The hardware control initializer is not needed. The full semantic execution mode has not been validated.

The dedicated runtime staging area is `/amax/lijingxuan/glmap-runtime/dovsg-hssd-20261126`. SHA-256 checks confirm the HOV-SG ViT-H/14 CLIP file and earlier navigation project's GroundingDINO SwinT file match the corresponding releases. They are referenced by symlink under the dedicated runtime. The original SAM2 large model differs from the available OVO SAM2.1 large. The downloader writes its own new files to `semantic-checkpoints/` on the storage volume. Its `status.json` counts only completed files. Matching RAM, SAM2, BERT, SuperPoint and LightGlue files must be present before running the full method. The exact source commits of GroundingDINO, RAM, SAM2, PyTorch3D and LightGlue are stored in `official-semantic-assets.json`. The upstream CPU and CUDA environment must also support compiled PyTorch3D box overlap, the perception stack, and Graphviz output. The shared HOV-SG base supplies Open3D, Faiss, GroundingDINO and OpenCLIP. The isolated overlay supplies the author-specified Supervision 0.14, Shapely 2.0.7, and additional dependencies.

### GPU gate and restart

The detached downloader, source guard, CPU builder and one-scene GPU supervisor each use a distinct `flock` lock. Read `semantic-checkpoints/status.json`, `stage-sources-v2.log`, `cpu-prepare-status.json`, `native-imports.json` (after import testing), and `semantic-gate.json` on 106. Graphviz was installed only in the isolated experiment prefix and its native SVG export was tested.

CPU preparation subsequently completed. All 12 required native modules imported. The compiled PyTorch3D overlap operator produced intersection volume 0.5 and IoU 0.33333337 on a pair of known unit boxes. Original DovSG loaders also produced 1,024-dimensional CLIP features and 311 LightGlue correspondences in a pair of real HSSD views. With a fixed chair/table vocabulary, the published GroundingDINO and SAM2 components independently detected the target chair at pixel IoU ≥ 0.5 in 5/5 and 4/5 initial views, respectively (`fixed-vocabulary-probe/result.json`). This diagnostic bypasses RAM tagging. Only the complete subsequent run can establish whether the tags, instance fusion and graph update work together.

After the 9 missing files are verified and the import gate succeeds, the supervisor queries physical GPU 1 twice 15 seconds apart. It requires at least 14,336 MiB free at both checks and binds the process to GPU 1's UUID. Only scene `102816036` is eligible. Native stage markers, model errors and predictions go in a fresh `semantic-runs/single-*/` directory. Source instance masks are opened only after both branches produce graphs. A successful chair check requires the best predicted chair to overlap the previous chair voxels at IoU ≥ 0.25 before the event and in the unchanged control, and at IoU < 0.25 after removal. Individual overlaps are saved. A completed first scene does not automatically launch any other scene.

```bash
cd /storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126/dovsg-prep
source ./dovsg-runtime.sh
# After fixing the error shown by the blocked stage, restart that stage as needed.
nohup flock -n cpu-prepare.lock bash prepare_cpu.sh > cpu-prepare-retry.log 2>&1 < /dev/null &
nohup flock -n semantic-gpu.lock "$DOVSG_PY" -u supervise_semantic.py --retry-failed > semantic-gate-retry.log 2>&1 < /dev/null &
```

### Frozen HSSD navigation comparison

The independent `static_queue.py` waits for a passed changed/unchanged semantic smoke. The original dynamic supervisor remains restricted to one scene. On passing this gate, the navigation queue builds new maps from **the same 16 task-independent RGB-D viewpoints per scene as Clio**. The DovSG input contains RGB, depth, intrinsics and camera pose. `static_hssd.py` verifies the parent frame hashes, writes an observation-only recorder, and never passes renderer instance masks or benchmark goal viewpoints to the map. OpenCV camera axes stay fixed during the Habitat Y-up to map Z-up conversion.

The author’s RGB-D semantic memory, instance fusion and scene graph run on these separate views. A category uses `InstanceLocalizer.localize_AonB(category,None)` to select the highest CLIP similarity instance. Its measured projected footprint goes into the identical near-region controller. The adapter checks that the selected 3-D points have the same centroid as the upstream query. The gravity-aligned transformation is inverted before projection into Habitat’s 5-cm grid.

`run_shared_nav.sh` verifies the frozen validator hash, checks the task manifest and writes each original Habitat trace under `hssd-nav-v1/official-run/paired-v1`. The separate score check recomputes STOP success, SPL, and input starting positions. `hssd-nav-v1/summary.json` is written only when all 12 original episodes are accounted for. Expansion is released only after the dynamic gate, 12 valid scores, actual motion and at least one native navigation success. Benchmarks on full scenes retain a separate accounting of pre-action undefined geodesics where the shared audit is present. Summary of the controller adaptation must be reported alongside its scores.

The first full native run built 5 initial instances, 6 under the unchanged control and 5 after removing the chair. It failed the **predeclared hard category** test. In the initial five frames, the most overlapping 2-D mask was called “green container” in four views (IoUs 0.927, 0.903, 0.787, 0.701) and “chair” in one (0.952). When queried afterwards through the author's actual open-vocabulary navigation lookup, the top-ranked object's overlaps with the old chair were 0.779 before the event, 0.707 in the unchanged branch and 0 after removal. The last result indicates that the previous chair location stopped being selected; DovSG's native top-1 still returns some object when no appropriate chair is observed. Preserve both analyses and labels. Before mapping the second scene, `holdout-protocol.json` froze the native query and the same .25 threshold. The downstream navigation queue may also start if this independent second-scene navigation query passes. See `retrieval-holdout.json` for its outcome.

That second scene passed both gates. Native chair-query IoU was 0.780 initially, 0.748 under the unchanged control, and 0 after removal. The resulting 12 original ObjectNav episodes were all executed and rescored in Habitat. Both scenes produced six first-action STOP results. Overall SR and SPL were zero. Native fusion retained zero of the 20 and 53 pre-filter objects in their separate 16-view maps. For a native empty set, the adapter returns an empty map after checking the exact source-stack location and the empty object collection at the author's concatenate operation.

Scorer-only coverage after completing all navigation traces found 8/51 and 25/56 target-category source instances appeared in at least one view, respectively. Exactly zero target instances in either scene appeared in three views, even before applying a minimum pixel-area or detection threshold. The upstream three-detections minimum was retained. This camera arrangement is unsuitable for ranking DovSG under sufficient observation coverage. The 1,248-episode expansion was withheld. `hssd-nav-v1/summary.json`, `posthoc-view-coverage.json`, and the 12 original-spec traces preserve the negative result.
