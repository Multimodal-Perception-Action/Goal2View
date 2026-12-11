"""Label each different candidate with Habitat's full official goal set, after execution."""
import gzip
import json
import sys
from collections import defaultdict

import numpy as np

from common import ROOT, atomic, manifest, result, save, sha
from run_scene import habitat, habitat_sim, inputs


def label_path(ds, key):
    return ROOT / "pools-exact" / "labels" / ds / (key+".json.gz")


def run(dsname, scene, phase):
    ids = [i for i in manifest(dsname)[phase][scene] if not label_path(dsname, scene+"/"+i).exists()]
    if not ids:
        return
    ds, cfg, *_ = inputs(dsname, scene, ids)
    tables = {}
    evaluated = 0
    with habitat.Env(config=cfg, dataset=ds) as env:
        for ep in ds.episodes:
            key = scene+"/"+ep.episode_id
            env.current_episode = ep
            env.reset()
            raw = json.loads(gzip.decompress(result("pools", dsname, key).read_bytes()))
            references = np.ascontiguousarray([v.agent_state.position for g in ep.goals for v in g.view_points], dtype="f4")
            assert len(references) and np.isfinite(references).all()
            ref_hash = sha(references.tobytes())
            if ref_hash not in tables:
                path = habitat_sim.MultiGoalShortestPath()
                path.requested_ends = references
                tables[ref_hash] = path, {}
            path, cache = tables[ref_hash]
            overlay = dict(key=key, reference_hash=ref_hash, pools={})
            for pool_name, entry in raw["pools"].items():
                points = np.ascontiguousarray(entry["points"], dtype="f4").reshape(-1, 3)
                assert sha(points.tobytes()) == entry["digest"]
                mask = []
                for j, p in enumerate(points):
                    pkey = p.tobytes()
                    if pkey not in cache:
                        path.requested_start = p
                        cache[pkey] = bool(env.sim.pathfinder.find_path(path) and path.geodesic_distance < .1)
                        evaluated += 1
                    if cache[pkey]:
                        mask.append(j)
                methods = {m: int(rr["index"] in mask) for m,rr in entry["methods"].items()}
                old = set(entry["official_indices"])
                overlay["pools"][pool_name] = dict(digest=entry["digest"], indices=mask, selected=methods,
                                                    added=len(set(mask)-old), removed=len(old-set(mask)))
            atomic(label_path(dsname, key), gzip.compress(json.dumps(overlay).encode()))
    print(dsname, scene, len(ids), "unique direct distance checks", evaluated, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

