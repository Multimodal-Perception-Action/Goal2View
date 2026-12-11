"""Independent endpoint-label check against the unfiltered official goal view set."""
import gzip
import json
import sys

import numpy as np

from common import ROOT, manifest, result, save
from run_scene import habitat, habitat_sim, inputs


def run(dataset):
    audited = []
    for scene, ids in manifest(dataset)["pilot"].items():
        ds, cfg, *_ = inputs(dataset, scene, ids)
        with habitat.Env(config=cfg, dataset=ds) as env:
            for ep in ds.episodes:
                env.current_episode = ep
                env.reset()
                key = scene + "/" + ep.episode_id
                row = json.loads(gzip.decompress(result("pools", dataset, key).read_bytes()))
                all_goals = np.array([v.agent_state.position for g in ep.goals for v in g.view_points], dtype="f4")
                pf = env.sim.pathfinder
                for name, entry in row["pools"].items():
                    pts = np.array(entry["points"], dtype="f4")
                    gold = set(entry["official_indices"])
                    # Cover known qualifying and unqualified points and all actually chosen endpoints.
                    select = set(i for r in entry["methods"].values() if (i := r["index"]) is not None)
                    for block in [sorted(gold), sorted(set(range(len(pts)))-gold)]:
                        if block:
                            select.update([block[0], block[len(block)//2], block[-1]])
                    for i in sorted(select):
                        test = habitat_sim.MultiGoalShortestPath()
                        test.requested_start = pts[i]
                        test.requested_ends = all_goals
                        reachable = pf.find_path(test)
                        official = reachable and test.geodesic_distance < .1
                        audited.append(dict(key=key, pool=name, i=i, agrees=official == (i in gold),
                                            filtered=int(i in gold), unfiltered=int(official)))
    summary = dict(dataset=dataset, checks=len(audited), disagreements=sum(not r["agrees"] for r in audited),
                   differing=[r for r in audited if not r["agrees"]])
    save(ROOT / "pools" / "readout" / (dataset+"-candidate-audit.json"), summary)
    print(summary, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

