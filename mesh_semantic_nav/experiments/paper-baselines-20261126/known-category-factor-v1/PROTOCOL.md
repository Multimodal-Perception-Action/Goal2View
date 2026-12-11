# Known-map category navigation, 2 × 2
Each episode gives all methods the same labelled mesh, all instances of the object category, the same multilayer navigation mesh, and the same start. The task loader, discrete action controller, version of the controller, 500-action limit, original Habitat success/STOP and official SPL are common. Distances to official viewpoints are evaluated after the four rollouts have finished. Initial distance, taken from evaluation metrics, is used only when reporting finite SPL.

| Cell | Candidate generator | Final continuous-pose visibility check |
|---|---|---|
| A | Habitat unoccluded NavMesh snap, adapted to labelled triangles | off |
| B | Habitat unoccluded NavMesh snap, adapted to labelled triangles | on |
| C | Dual-map multiheight dockable region | off |
| D | Dual-map multiheight dockable region | on |

The Habitat generator executes the unmodified functions `unoccluded_navmesh_snap` and `snap_point_is_occluded` from Habitat-Lab v0.3.3. The application adapter supplies labelled first-hit triangle intersections for datasets whose static environment physically appears as a single stage. No ignored object IDs are passed. Target anchors are the mesh bounding-box center and a deterministically sampled set of up to 31 target-surface points per instance. The official accepted-height ray test retains default granularity and local random-search parameters. Geometry and NavMesh sampling seeds depend on scene, instance and navigable component, independent of episode scores.

For both generators, candidates are sampled without replacement from their own unique generated coordinates, capped at 32 per instance and 256 per category in the start component, with round-robin coverage across instances. A shortage in one pool does not shrink the other. The cap equalises the maximum number returned, not the construction cost or actual number generated. The original unrestricted dual-system result and this capped factorial result correspond to different protocols.

All four actors can replan among available instances on route or execution failures. With the check on, the existing controller verifies target visibility at the current pose, turns or rejects a stand if needed. With the check off, it issues STOP on entry to the same horizontal goal-cell and height tolerance. Candidate mask, planned endpoints, per-action positions, actual STOP and original Habitat metrics are saved per episode. Raw records are under `episodes/<dataset>/<scene>/<episode>.json.gz`. SHA-256 digests identify candidate pools paired between stop modes. `readout` contains episode rows, paired B–D rows, and per-dataset summaries. All episodes count in SR, with finite positive-initial-distance denominator reported separately for SPL. Scene-cluster bootstrap uses 10,000 sampled scene sets, over 42 HSSD and 11 MP3D buildings in the full evaluation. Each pilot covers two buildings.

Run `python3 dispatch_factor.py` on 106. It freezes code and task maps, completes and audits each dataset’s 12-task pilot, and then executes both full sets. Existing completed episode files are reused on restart. For a separate prespecified holdout, provide the dataset, scene, config, mesh and manifest via `CATEGORY_FACTOR_ADAPTER`, and invoke `run_factor.run(dataset,scene,phase,groups={k:run_factor.GROUPS[k] for k in ("B","D")})`.

