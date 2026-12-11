"""Execute paired arms on the original simulator; evaluate only after STOP."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
sys.path[:0] = [str(E / 'visible-stop-147-independent-v1'), str(E / 'instance-observability-v1')]
from context147 import geometry, Surface, habitat, reset, finite, write
from matched_factors import MatchedNavigator

ARMS = {'neither': (False, False), 'views': (True, False), 'recovery': (False, True),
        'both': (True, True)}

def pool_digest(actor):
    digest = hashlib.sha256()
    for arr in (actor.pts, actor.owners, actor.islands):
        a = np.ascontiguousarray(arr)
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()

def run(stage, ds, scene, shard, count):
    protocol = json.loads((ROOT / 'protocol.json').read_bytes())
    ids = protocol['tasks'][ds][stage][scene][shard::count]
    todo = [i for i in ids if any(not (ROOT/'runs'/arm/ds/scene/(i+'.json.gz')).exists() for arm in ARMS)]
    if not todo:
        return
    data, cfg, params = geometry(ds, scene, todo)
    with habitat.Env(config=cfg, dataset=data) as env:
        surface = Surface(env.sim.pathfinder, *params)
        digests = {}
        for ep in data.episodes:
            key = scene + '/' + ep.episode_id
            for arm, flags in ARMS.items():
                dest = ROOT/'runs'/arm/ds/(key+'.json.gz')
                if dest.exists():
                    continue
                reset(env, ep, key)
                start = env.sim.get_agent_state().position
                assert np.linalg.norm(start - ep.start_position) < .01
                initial = finite(env.get_metrics()['distance_to_goal'])
                actor = MatchedNavigator(env.sim, surface, ep.object_category, *flags)
                digest = pool_digest(actor)
                assert digest == digests.setdefault(ep.object_category, digest)
                actions, positions = [], [start.tolist()]
                while not env.episode_over:
                    action = actor.act().lower()
                    env.step(action)
                    actions.append(action)
                    positions.append(env.sim.get_agent_state().position.tolist())
                metrics = env.get_metrics()
                final = finite(metrics['distance_to_goal'])
                sr = int(metrics['success'])
                assert sr == int(actions[-1] == 'stop' and final is not None and final < .1)
                length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
                spl = finite(metrics['spl']) if initial is not None and initial > 0 else None
                if spl is not None:
                    assert abs(spl - sr * initial / max(initial, length)) < .0001
                if arm == 'both':
                    archive = E/'instance-observability-v1/runs/views_recovery'/ds/(key+'.json.gz')
                    old = json.loads(gzip.decompress(archive.read_bytes()))
                    assert actions == old['actions'] and np.array_equal(positions, old['positions']), key
                if not flags[1]:
                    assert not any(e['kind'] in ('recover','replace_stand') for e in actor.events)
                if not flags[0]:
                    assert not any(e['kind'] == 'view_switch' for e in actor.events)
                write(dest, dict(key=key, arm=arm, protocol=protocol['sha256'], category=ep.object_category,
                    pool=digest, eligible=actor.eligibility, start=positions[0], initial=initial,
                    success=sr, spl=spl, length=length, final=final, reason=actor.stop_reason,
                    events=actor.events, actions=actions, positions=positions))
            print(key, flush=True)

if __name__ == '__main__':
    stage, dataset, scene, shard, count = sys.argv[1:]
    run(stage, dataset, scene, int(shard), int(count))
