"""Execute arrival-only transfer and matched internal controls in Habitat."""
import gzip
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
TRANSFER = E / 'external-full-dual-transfer-v1'
FACTOR = E / 'observability-recovery-factor-v1'
FINAL = E / 'final-stop-height-v1'
sys.path[:0] = [str(FINAL), str(E / 'instance-observability-v1'), str(TRANSFER), str(FACTOR)]
import frozen_nav
import frozen_policy
# Route every original backend's inheritance to the same pair of frozen classes.
sys.modules['nav3d'] = frozen_nav
sys.modules['station_policy'] = frozen_policy
from transfer import (ReadOnlyScores, TransferGraph, TransferScorer, Surface, LayeredSkeleton,
                      atomic, sha, seed, inputs, habitat, finite, perform)
from matched_factors import MatchedNavigator
module_spec = importlib.util.spec_from_file_location('dualstance_final_controller', FINAL/'run.py')
final_run = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(final_run)
Policy = final_run.Policy
assert Policy.__init__.__globals__['ROOT'] == FINAL
assert frozen_nav.Navigator in TransferScorer.__mro__ and frozen_policy.SupportedNavigator in TransferGraph.__mro__
assert MatchedNavigator.__mro__[1] is frozen_policy.SupportedNavigator

def read(path):
    with gzip.open(path) as f:
        return json.load(f)

def accept_arrival(self, visible_fraction):
    self.arrival_calls += 1
    if visible_fraction < 4/48:
        self.low_scores += 1
    return True

def execute(stage, dataset, scene, group, shard, stride):
    spec = json.loads((ROOT/'protocol.json').read_bytes())
    ids = spec['tasks'][dataset][stage][scene][shard::stride]
    methods = spec['groups'][group]
    if stage == 'full':
        methods = [m for m in methods if m != 'full_reference']
    def dest(m, i):
        return ROOT/'runs'/m/dataset/scene/(i+'.json.gz')
    todo = [i for i in ids if any(not dest(m, i).exists() for m in methods)]
    if not todo:
        return
    data,cfg,maps,camera,(rays,vertices,faces) = inputs(dataset,scene,todo)
    assert {ep.episode_id for ep in data.episodes} == set(todo)
    settings = cfg.habitat.simulator
    surface = scorer = graph = None
    # canonical labels for the stored trajectory of each ablation comparator
    labels = ['stop','move_forward','turn_left','turn_right']
    with habitat.Env(config=cfg,dataset=data) as env:
        for ep in data.episodes:
            eid = ep.episode_id
            key = scene+'/'+eid
            ref = read(E/'shared-dual-endpoints-v1/highest/episodes'/dataset/(key+'.json.gz'))
            for method in methods:
                out = dest(method, eid)
                if out.exists():
                    continue
                env.current_episode = ep
                env.seed(seed(key))
                env.reset()
                start = env.sim.get_agent_state().position.copy()
                initial = finite(env.get_metrics()['distance_to_goal'])
                assert start.tolist() == ref['start'] and initial == ref['initial']
                if surface is None:
                    surface = Surface(env.sim.pathfinder,maps,scene,rays,camera,settings.forward_step_size,
                                      math.radians(settings.turn_angle),E/'pool-planner-cross-v1/cache-route'/dataset)
                if method in ('height_only','full_reference'):
                    arm = 'start_height' if method=='height_only' else 'no_stop_check'
                    actor = Policy(env.sim, surface, ep.object_category, arm, start[1], .5)
                    previous = FINAL/'runs'/arm/dataset/(key+'.json.gz')
                elif group == 'factor':
                    select, recover = spec['factor_flags'][method]
                    actor = MatchedNavigator(env.sim,surface,ep.object_category,select,recover)
                    previous = FACTOR/'runs'/method/dataset/(key+'.json.gz')
                elif method=='hovsg':
                    if graph is None:
                        assert (E/'pool-planner-cross-v1/skeletons'/dataset/(scene+'.npz')).is_file()
                        graph=LayeredSkeleton(surface)
                    actor=TransferGraph(env.sim,surface,ep.object_category,graph)
                    previous=TRANSFER/'runs'/method/dataset/(key+'.json.gz')
                else:
                    if scorer is None:
                        scorer=ReadOnlyScores(surface,vertices,faces,dataset)
                        scorer.validated_view_search=True
                    actor=TransferScorer(env.sim,surface,ep.object_category,method,scorer,key)
                    previous=TRANSFER/'runs'/method/dataset/(key+'.json.gz')
                actor.arrival_calls = actor.low_scores = 0
                actor.accept_stop = accept_arrival.__get__(actor)
                island = surface.pf.get_island(start.astype('f4'))
                mask = actor.islands == island
                all_reachable = surface.goals(ep.object_category)[2] == island
                digest = sha(np.ascontiguousarray(actor.pts[all_reachable]).tobytes()
                             +np.ascontiguousarray(actor.owners[all_reachable]).tobytes())
                assert digest == ref['candidate_digest'] and int(all_reachable.sum()) == ref['count']
                if method=='height_only':
                    assert np.array_equal(mask, all_reachable & (np.abs(actor.pts[:,1].astype(float)-float(start[1]))<=.5))
                else:
                    assert np.array_equal(mask,all_reachable)
                result=perform(env,actor,initial)
                old=read(previous)
                old_actions = old['actions']
                if old_actions and isinstance(old_actions[0],str):
                    old_actions = [labels.index(a) for a in old_actions]
                if method=='full_reference' or actor.low_scores==0:
                    assert result['actions']==old_actions and np.array_equal(result['positions'],old['positions']), (method,key)
                    assert result['success']==old['success']
                    if initial is not None and initial>0:
                        assert abs(result['spl']-old['spl'])<1e-7
                if group=='factor' and method in spec['factor_flags']:
                    select, recover=spec['factor_flags'][method]
                    assert select or all(e['kind']!='view_switch' for e in actor.events)
                    assert recover or all(e['kind'] not in ('recover','replace_stand') for e in actor.events)
                result.update(key=key,dataset=dataset,method=method,category=ep.object_category,initial=initial,
                              digest=digest,candidates=int(mask.sum()),arrival_calls=actor.arrival_calls,
                              low_scores=actor.low_scores,prior_hit=old['success'],events=actor.events,
                              protocol=spec['hash'])
                atomic(out,gzip.compress(json.dumps(result,allow_nan=False,separators=(',',':')).encode(),2))
            print(dataset,key,group,flush=True)

if __name__=='__main__':
    stage,ds,scene,group,k,n=sys.argv[1:]
    execute(stage,ds,scene,group,int(k),int(n))

