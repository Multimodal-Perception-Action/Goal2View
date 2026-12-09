import gzip
import json
import math
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from common import OLD, ROOT, POOLS, SCORES, atomic, manifest, result, seed, sha, validate_run
from run_scene import EndpointMap, Surface, execute, finite, habitat, habitat_sim, inputs
sys.path.insert(0, str(OLD / "mapg_component"))
from score import engine
from dual_map.hssd_policy import NEAR_METRES


class Pools(EndpointMap):
    def bim_score(self, *args):
        return 0.0

    def __init__(self, surf, v, f, rng_seed):
        super().__init__(surf, v, f, rng_seed)
        self.items = {int(e["node_id"]): e for e in surf.entities}
        self.tables = {}
        self.near = {}

    def geometry(self, oid):
        s = self.surface
        item = self.items[oid]
        with np.load(s.maps / (s.scene + ".npz")) as masks:
            mask = masks[str(oid)]
        pad = math.ceil(NEAR_METRES / s.sem_res) + 2
        distance = distance_transform_edt(~np.pad(mask, pad)) * s.sem_res
        lower = (np.array(item["origin_xz"]) - pad) * s.sem_res
        extent = (np.array(distance.shape[::-1]) - 1) * s.sem_res
        ids = np.asarray(sorted(s.tree.query_ball_point(lower + extent / 2,
                                 np.linalg.norm(extent) / 2 + s.sem_res)), dtype=int)
        pts = s.points[ids]
        uv = np.rint((pts[:, [0, 2]] - lower) / s.sem_res).astype(int)
        valid = ((uv >= 0) & (uv < distance.shape[::-1])).all(axis=1)
        valid &= (pts[:, 1] >= item["min_y"] - 2.1) & (pts[:, 1] <= item["max_y"] + .3)
        uv, pts = uv[valid], pts[valid]
        d = distance[uv[:, 1], uv[:, 0]]
        pts = pts[(d > 0) & (d <= NEAR_METRES)].astype("f4")
        islands = np.array([s.pf.get_island(p) for p in pts], int)
        return pts, islands

    def get(self, oid, category, island):
        key = oid, island
        if key in self.tables:
            return self.tables[key]
        s = self.surface
        if oid not in self.groups:
            self.groups[oid] = self.build(oid)
            self.near[oid] = self.geometry(oid)
        wide, _, _, _ = self.groups[oid][island]
        geo, memberships = self.near[oid]
        dual, owners, floors, _ = s.goals(category)
        raw = [wide, geo[memberships == island], dual[(owners == oid) & (floors == island)]]
        sizes = dict(zip(POOLS, map(len, raw)))
        k = min(100, *sizes.values())
        # Spatially identical candidates receive the same deterministic sampling priority.
        # The original wide pool retains its original order when no thinning is required.
        prior = lambda p: sha(str((self.seed, oid, island)).encode() + p.tobytes())
        tables = {}
        vertices = self.v[self.f[self.faces[oid]]].reshape(-1, 3)
        dimensions = np.ptp(vertices, axis=0).tolist()
        for name, pts in zip(POOLS, raw):
            if len(pts) > k:
                indices = sorted(range(len(pts)), key=lambda i: prior(pts[i]))[:k] if k else []
                pts = pts[np.asarray(sorted(indices), int)]
            pts = np.ascontiguousarray(pts, dtype="f4").reshape(-1, 3)
            assert len(pts) == k and len(np.unique(pts, axis=0)) == k
            if k:
                eyes = pts.copy()
                eyes[:, 1] += s.camera[0]
                vis, _ = s.rays.measure(eyes, oid, hfov=s.camera[1], vfov=s.camera[2])
                pdf = np.array([engine.score_point(p, self.centers[oid],
                               dict(theta=0., phi=0., kappa=0.), 1., dimensions) for p in pts])
                assert np.isfinite(pdf).all() and np.isfinite(vis).all()
                options = dict(mapg=np.flatnonzero(pdf == pdf.max()),
                               visibility=np.flatnonzero(vis >= max(4/48, .65 * vis.max())))
            else:
                options = {m: [] for m in SCORES}
            tables[name] = (pts, options)
        self.tables[key] = (tables, sizes)
        return tables, sizes

    def pick(self, start, pts, options):
        if not len(options):
            return None
        path = habitat_sim.MultiGoalShortestPath()
        path.requested_start = start.astype("f4")
        path.requested_ends = pts[options]
        if self.surface.pf.find_path(path):
            return int(options[path.closest_end_point_index])
        return None


def reference_mask(pf, pts, references):
    # 3D Euclidean distance lower-bounds geodesic distance. Only the scorer enters here.
    tree = cKDTree(references)
    hit = []
    for idx, close in enumerate(tree.query_ball_point(pts, .10001)):
        if close:
            p = habitat_sim.MultiGoalShortestPath()
            p.requested_start, p.requested_ends = pts[idx], references[close]
            if pf.find_path(p) and p.geodesic_distance < .1:
                hit.append(idx)
    return hit


def run(dsname, scene, phase):
    ids = [i for i in manifest(dsname)[phase][scene] if not result("pools", dsname, scene + "/" + i).exists()]
    if not ids:
        return
    fixed = json.loads((ROOT / "frozen" / (dsname + "-instances.json")).read_bytes())
    ds, cfg, maps, camera, (rays, vertices, faces) = inputs(dsname, scene, ids)
    simcfg = cfg.habitat.simulator
    with habitat.Env(config=cfg, dataset=ds) as env:
        policies = None
        for ep in ds.episodes:
            key = scene + "/" + ep.episode_id
            def reset():
                env.current_episode = ep
                env.seed(seed(key))
                env.reset()
                pos = env.sim.get_agent_state().position
                assert np.linalg.norm(pos - ep.start_position) < .01
                return pos
            start = reset()
            initial = finite(env.get_metrics()["distance_to_goal"])
            if policies is None:
                surf = Surface(env.sim.pathfinder, maps, scene, rays, camera, simcfg.forward_step_size,
                               np.deg2rad(simcfg.turn_angle), ROOT / "cache-pools" / dsname)
                policies = Pools(surf, vertices, faces, int(sha(scene.encode())[:8], 16))
            oid = fixed[key]
            if oid is None:
                tables = {n: (np.empty((0, 3), "f4"), {m: [] for m in SCORES}) for n in POOLS}
                sizes = dict.fromkeys(POOLS, 0)
            else:
                assert policies.items[oid]["category"] == ep.object_category
                tables, sizes = policies.get(oid, ep.object_category, surf.pf.get_island(start.astype("f4")))
            rec = dict(key=key, category=ep.object_category, instance=oid, start=start.tolist(),
                       initial=initial, raw_size=sizes, pools={})
            for n, (pts, options) in tables.items():
                entry = dict(points=pts.tolist(), digest=sha(pts.tobytes()), methods={})
                for m in SCORES:
                    idx = policies.pick(start, pts, options[m])
                    goal = pts[idx].tolist() if idx is not None else None
                    reset()
                    r = execute(env, goal, policies.centers.get(oid), surf.turn)
                    validate_run(r, initial)
                    r["index"] = idx
                    entry["methods"][m] = r
                rec["pools"][n] = entry
            # No official goal positions enter the selection or execution call graph.
            refs = np.asarray([v.agent_state.position for g in ep.goals for v in g.view_points], "f4")
            assert len(refs) and np.isfinite(refs).all()
            for n, (pts, _) in tables.items():
                entry = rec["pools"][n]
                match = reference_mask(surf.pf, pts, refs)
                entry["official_indices"] = match
                for r in entry["methods"].values():
                    r["selected_official"] = r["index"] in match
            atomic(result("pools", dsname, key), gzip.compress(json.dumps(rec, allow_nan=False).encode(), compresslevel=2))
            print(key, sizes, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

