"""Run the archived Snap proposer with the original shared navigation policy."""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
ARCHIVE = E / "external-full-dual-transfer-v1"
sys.path.insert(0, str(ARCHIVE))
from transfer import (Navigator, ReadOnlyScores, ScoringBackend, Surface, TransferScorer,
                      atomic, finite, habitat, inputs, perform, seed, sha)


def read(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


class LegacySnap(ScoringBackend):
    def __init__(self, sim, surface, category, scorer, key):
        self.ext_method, self.ext_scorer, self.ext_key = "habitat_snap", scorer, key
        self.backend_calls = 0
        super().__init__(sim, surface, category)


def run(stage, ds, scene, offset, stride):
    spec = json.loads((ARCHIVE / "protocol.json").read_bytes())
    assert sha((ARCHIVE / "transfer.py").read_bytes()) == spec["sources"]["external-full-dual-transfer-v1/transfer.py"]
    keys = spec["tasks"][ds][stage][scene][int(offset)::int(stride)]
    dest = ROOT / "runs" / ds / scene
    pending = [i for i in keys if not (dest / (i+".json.gz")).is_file()]
    if not pending:
        return
    data, cfg, maps, camera, (rays, vertices, faces) = inputs(ds, scene, pending)
    assert {ep.episode_id for ep in data.episodes} == set(pending)
    settings = cfg.habitat.simulator
    surface = None
    with habitat.Env(config=cfg, dataset=data) as env:
        for ep in data.episodes:
            i = ep.episode_id
            key = scene + "/" + i
            new = read(ARCHIVE / "runs/habitat_snap" / ds / (key+".json.gz"))
            reference = read(E / "shared-dual-endpoints-v1/highest/episodes" / ds / (key+".json.gz"))
            def reset():
                env.current_episode = ep
                env.seed(seed(key))
                env.reset()
            reset()
            start = env.sim.get_agent_state().position.copy()
            initial = finite(env.get_metrics()["distance_to_goal"])
            assert start.tolist() == reference["start"] == new["positions"][0]
            assert initial == new["initial"] == reference["initial"]
            if surface is None:
                surface = Surface(env.sim.pathfinder, maps, scene, rays, camera, settings.forward_step_size,
                                  math.radians(settings.turn_angle), E / "pool-planner-cross-v1/cache-route" / ds)
                scorer = ReadOnlyScores(surface, vertices, faces, ds)
            actor = LegacySnap(env.sim, surface, ep.object_category, scorer, key)
            assert actor.act.__func__ is Navigator.act
            mask = actor.islands == surface.pf.get_island(start.astype("f4"))
            digest = sha(np.ascontiguousarray(actor.pts[mask]).tobytes() + np.ascontiguousarray(actor.owners[mask]).tobytes())
            count = int(mask.sum())
            assert digest == reference["candidate_digest"] == new["digest"]
            assert count == reference["count"] == new["count"]
            result = perform(env, actor, initial)
            if stage == "pilot":
                reset()
                modern = TransferScorer(env.sim, surface, ep.object_category, "habitat_snap", scorer, key)
                check = perform(env, modern, initial)
                assert check["actions"] == new["actions"] and check["positions"] == new["positions"]
                assert (check["success"], check["spl"]) == (new["success"], new["spl"])
            result.update(dataset=ds, key=key, category=ep.object_category, initial=initial,
                          digest=digest, count=count, backend_calls=actor.backend_calls,
                          archived_protocol=spec["run_sha256"], implementation=sha(Path(__file__).read_bytes()),
                          pilot_new_replay_verified=stage == "pilot")
            atomic(dest / (i+".json.gz"), gzip.compress(json.dumps(result, allow_nan=False).encode(), 2))


if __name__ == "__main__":
    run(*sys.argv[1:])
