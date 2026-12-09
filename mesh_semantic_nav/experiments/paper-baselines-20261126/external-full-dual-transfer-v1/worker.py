import gzip, json, math, os, sys
from pathlib import Path
import numpy as np
from transfer import (ROOT,E,ReadOnlyScores,TransferGraph,TransferScorer,SupportedNavigator,
                      LayeredSkeleton,Surface,atomic,sha,seed,inputs,habitat,finite,perform)
METHODS={'fast':['mapg','ok_robot','bim','partnr_shared','hovsg','habitat_snap'],
         'view':['mt_eqa_224'],'check':['views_recovery']}
def read(path):
    with gzip.open(path) as f:return json.load(f)
def run(stage,ds,scene,lane):
    protocol=json.loads((ROOT/'protocol.json').read_bytes())
    ids=protocol['tasks'][ds][stage][scene]
    methods=METHODS[lane]
    def path(m,i):return ROOT/'runs'/m/ds/scene/(i+'.json.gz')
    todo=[i for i in ids if any(not path(m,i).exists() for m in methods)]
    if not todo:return
    data,cfg,maps,camera,(rays,v,f)=inputs(ds,scene,todo)
    settings=cfg.habitat.simulator
    surf=scorer=graph=None
    with habitat.Env(config=cfg,dataset=data) as env:
        for ep in data.episodes:
            i=ep.episode_id; key=scene+'/'+i
            ref=read(E/'shared-dual-endpoints-v1/highest/episodes'/ds/(key+'.json.gz'))
            for method in methods:
                if path(method,i).exists():continue
                env.current_episode=ep
                env.seed(seed(key));env.reset()
                start=env.sim.get_agent_state().position.copy()
                initial=finite(env.get_metrics()['distance_to_goal'])
                assert start.tolist()==ref['start'] and initial==ref['initial']
                if surf is None:
                    surf=Surface(env.sim.pathfinder,maps,scene,rays,camera,settings.forward_step_size,
                                 math.radians(settings.turn_angle),E/'pool-planner-cross-v1/cache-route'/ds)
                if method=='views_recovery':
                    actor=SupportedNavigator(env.sim,surf,ep.object_category,True)
                elif method=='hovsg':
                    if graph is None:
                        assert (E/'pool-planner-cross-v1/skeletons'/ds/(scene+'.npz')).is_file()
                        graph=LayeredSkeleton(surf)
                    actor=TransferGraph(env.sim,surf,ep.object_category,graph)
                else:
                    if scorer is None:
                        scorer=ReadOnlyScores(surf,v,f,ds)
                        scorer.validated_view_search=True
                        if lane=='view':
                            assert all((E/'category-all-standpoints-v1/iou-checks'/name).exists() for name in
                                ['hssd-106879080_174887211.json','mp3d-2azQ1b91cZZ.json'])
                    actor=TransferScorer(env.sim,surf,ep.object_category,method,scorer,key)
                mask=actor.islands==surf.pf.get_island(start.astype('f4'))
                digest=sha(np.ascontiguousarray(actor.pts[mask]).tobytes()+np.ascontiguousarray(actor.owners[mask]).tobytes())
                assert digest==ref['candidate_digest'] and int(mask.sum())==ref['count']
                r=perform(env,actor,initial)
                if lane=='check':
                    original=read(E/'instance-observability-v1/runs/views_recovery'/ds/(key+'.json.gz'))
                    assert r['actions']==[['stop','move_forward','turn_left','turn_right'].index(a) for a in original['actions']]
                    assert r['success']==original['success'] and r['spl']==original['spl']
                    assert np.allclose(r['positions'],original['positions'],rtol=0,atol=1e-6)
                r.update(key=key,category=ep.object_category,method=method,dataset=ds,initial=initial,
                         digest=digest,count=int(mask.sum()),instances=len(np.unique(actor.owners[mask])),
                         protocol=protocol['run_sha256'],events=actor.events,backend_calls=getattr(actor,'backend_calls',0),
                         skeleton_plans=getattr(actor,'skeleton_plans',0))
                if lane!='check' and not r['backend_calls']:
                    assert not r['plans'] and set(r['actions']).issubset({0,2,3})
                    baseline=ref['methods']['detour']
                    assert r['actions']==baseline['actions'] and r['positions']==baseline['positions']
                    r['stationary_before_plan']=True
                if method=='hovsg':r['old_shared']={k:ref['methods']['hov'][k] for k in ['success','spl','length_m']}
                atomic(path(method,i),gzip.compress(json.dumps(r,allow_nan=False).encode(),2))
                print(ds,key,method,r['success'],flush=True)
if __name__=='__main__':
    import fcntl
    stage,ds,scene,lane=sys.argv[1:]
    lock=ROOT/'scene-locks'/lane/ds/(scene+'.lock')
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        run(stage,ds,scene,lane)
