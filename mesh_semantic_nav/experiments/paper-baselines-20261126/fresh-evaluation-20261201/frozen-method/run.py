import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
sys.path[:0]=[str(E/'visible-stop-147-independent-v1'),str(E/'instance-observability-v1')]
from context147 import geometry, Surface, habitat, reset, finite, write
from frozen_policy import SupportedNavigator


class Policy(SupportedNavigator):
    def __init__(self, sim, surface, category, arm, start_y, slack):
        super().__init__(sim,surface,category,use_views=True)
        self.verify = arm != 'no_stop_check'
        self.stop_tests = self.below_gate = 0
        original=self.islands
        self.allowed=np.ones(len(original),bool)
        if arm=='start_height':
            self.allowed=np.abs(self.pts[:,1].astype(float)-float(start_y))<=slack
            if not self.allowed.all():
                self.islands=np.where(self.allowed,original,-2147483648)
                self.cells={c:kept for c,ids in self.cells.items()
                            if (kept:=[i for i in ids if self.allowed[i]])}

    def accept_stop(self, score):
        self.stop_tests+=1
        visible=score>=4/48
        self.below_gate+=int(not visible)
        return visible or not self.verify


def digest_pool(actor):
    digest=hashlib.sha256()
    for a in (actor.pts,actor.owners,actor.surface.goals(actor.category)[2]):
        a=np.ascontiguousarray(a)
        digest.update(str((a.shape,a.dtype.str)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def run(stage,ds,scene,offset,stride):
    spec=json.loads((ROOT/'protocol.json').read_bytes())
    ids=spec['tasks'][ds][stage][scene][int(offset)::int(stride)]
    def path(a,i):return ROOT/'runs'/a/ds/scene/(i+'.json.gz')
    todo=[i for i in ids if any(not path(a,i).exists() for a in spec['arms'])]
    if not todo:return
    data,cfg,params=geometry(ds,scene,todo)
    assert {ep.episode_id for ep in data.episodes}==set(todo)
    with habitat.Env(config=cfg,dataset=data) as env:
        surf=Surface(env.sim.pathfinder,*params)
        for ep in data.episodes:
            i=ep.episode_id
            key=scene+'/'+i
            archive=read(E/'observability-recovery-factor-v1/runs/both'/ds/(key+'.json.gz'))
            for arm in spec['arms']:
                if path(arm,i).is_file():continue
                reset(env,ep,key)
                start=env.sim.get_agent_state().position.copy()
                initial=finite(env.get_metrics()['distance_to_goal'])
                assert start.tolist()==archive['start'] and initial==archive['initial'] and ep.object_category==archive['category']
                actor=Policy(env.sim,surf,ep.object_category,arm,start[1],spec['height_slack_m'])
                pool=digest_pool(actor)
                assert pool==archive['pool']
                island=surf.pf.get_island(start.astype('f4'))
                all_reachable=surf.goals(ep.object_category)[2]==island
                actual=actor.islands==island
                assert np.array_equal(actual,actor.allowed & all_reachable)
                actions=[]; positions=[start.tolist()]
                while not env.episode_over:
                    action=actor.act().lower()
                    env.step(action)
                    actions.append(action);positions.append(env.sim.get_agent_state().position.tolist())
                metrics=env.get_metrics()
                distance=finite(metrics['distance_to_goal'])
                hit=int(metrics['success'])
                assert hit==int(actions[-1]=='stop' and distance is not None and distance<.1)
                length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
                spl=finite(metrics['spl']) if initial is not None and initial>0 else None
                if spl is not None:assert abs(spl-hit*initial/max(initial,length))<.0001
                if arm=='full' or (arm=='start_height' and actor.allowed.all()) or (arm=='no_stop_check' and not actor.below_gate):
                    assert actions==archive['actions'] and np.array_equal(positions,archive['positions']), (key,arm)
                    assert (hit,spl)==(archive['success'],archive['spl'])
                if arm=='start_height':
                    assert all(abs(p['endpoint'][1]-float(start[1]))<=spec['height_slack_m'] for p in actor.trace)
                write(path(arm,i),dict(key=key, dataset=ds, arm=arm, protocol=spec['hash'], pool=pool,initial=initial,
                      category=ep.object_category, start_y=float(start[1]), candidates_all=int(all_reachable.sum()),
                      candidates_used=int(actual.sum()),stop_checks=actor.stop_tests, below_gate=actor.below_gate,
                      success=hit,spl=spl,final=distance,length=length,reason=actor.stop_reason,
                      plans=actor.trace,events=actor.events,actions=actions,positions=positions))


if __name__=='__main__':run(*sys.argv[1:])
