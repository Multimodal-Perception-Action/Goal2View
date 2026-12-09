import fcntl
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
sys.path.insert(0,str(E/'pool-planner-cross-v1'))
from common import atomic, manifest, seed, validate_run
from run_scene import inputs, habitat, habitat_sim, finite, ShortestPathFollower, quat_rotate_vector
from station import Station, route


def execute(env,station,goal,turn):
    follower=ShortestPathFollower(env.sim,.1,return_one_hot=False,stop_on_error=False)
    state=env.sim.get_agent_state()
    positions=[state.position.tolist()]; actions=[]; headings=[];events=[]; waypoint=0;attempt=0
    method=station.method
    failed='no_independent_proposal' if goal is None else None
    reason='step_limit'
    target=np.array(goal['point'],'f4') if goal else None
    center=np.array(goal['center']) if goal else None
    planned_quality=goal['quality'] if goal else None
    path=np.asarray(goal.get('waypoints',[]),'f4') if goal else []
    while not env.episode_over:
        state=env.sim.get_agent_state();p=state.position
        f=quat_rotate_vector(state.rotation,np.array([0.,0.,-1.]))
        yaw=math.atan2(f[2],f[0]);headings.append(yaw)
        action=2
        if not failed:
            if method=='hovsg' and len(path):
                while waypoint<len(path)-1 and np.linalg.norm(path[waypoint]-p)<=.22:
                    waypoint+=1
                # Skip short skeleton segments only when the NavMesh geodesic is
                # locally direct and no longer than the traversed skeleton arc.
                if waypoint<len(path)-1 and np.linalg.norm(path[waypoint]-p)<1.3:
                    k=waypoint
                    while k+1<len(path) and k-waypoint<24 and np.linalg.norm(path[k+1]-p)<.85:
                        k+=1
                    while k>waypoint:
                        span=np.linalg.norm(path[k]-p)
                        link=route(station.pf,p,path[k])
                        if link and link[0]<=span+.045:waypoint=k;break
                        k-=1
                dest=path[waypoint]
            else:dest=target
            final=method!='hovsg' or waypoint>=len(path)-1
            if final and np.linalg.norm(p-target)<=.1:
                desired=math.atan2(center[2]-p[2],center[0]-p[0])
                delta=math.atan2(math.sin(desired-yaw),math.cos(desired-yaw))
                if method!='mapg' and abs(delta)>turn*.5+1e-5:
                    action=3 if delta>0 else 2
                elif method=='bim':
                    q=station.view(goal['oid'],p,yaw)
                    events.append(dict(step=len(actions),actual=q,planned=planned_quality,attempt=attempt))
                    if q>=.8*planned_quality:action=0;reason='method_arrived'
                    elif attempt<2:
                        attempt+=1
                        z=station.proposal(goal['oid'],station.pf.get_island(p),attempt)
                        if z:
                            target=np.array(z['points'][0],'f4');planned_quality=z['quality']
                            events[-1]['new_target']=target.tolist()
                        else:failed='no_inspection_retry'
                    else:failed='inspection_quality_exhausted'
                else:action=0;reason='method_arrived'
            else:
                try:
                    move=int(follower.get_next_action(np.asarray(dest,'f4')) or 0)
                except habitat_sim.errors.GreedyFollowerError:
                    move=0
                if move:action=move
                elif method=='hovsg' and not final and np.linalg.norm(p-dest)<.25:waypoint+=1
                else:failed='follower_failed_before_arrival'
            if failed:events.append(dict(step=len(actions),cause=failed))
        # A planner abort must not collect accidental success via a fallback STOP.
        env.step(action);actions.append(action);positions.append(env.sim.get_agent_state().position.tolist())
    m=env.get_metrics()
    return dict(success=int(m['success']),spl=finite(m['spl']),final=finite(m['distance_to_goal']),actions=actions,
                positions=positions,yaw_before=headings,events=events,reason=failed or reason,final_target=None if target is None else target.tolist(),
                length_m=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()))


def run(dsname,scene,phase,method):
    ids=manifest(dsname)[phase][scene]
    out=ROOT/'episodes'/method/dsname/scene
    ids=[i for i in ids if not (out/(i+'.json.gz')).exists()]
    if not ids:return
    ds,cfg,maps,cam,geom=inputs(dsname,scene,ids)
    turn=math.radians(cfg.habitat.simulator.turn_angle)
    with habitat.Env(config=cfg,dataset=ds) as env:
        station=None
        for ep in ds.episodes:
            key=scene+'/'+ep.episode_id
            env.current_episode=ep;env.seed(seed(key));env.reset()
            start=env.sim.get_agent_state().position.copy()
            initial=finite(env.get_metrics()['distance_to_goal'])
            assert np.linalg.norm(start-np.asarray(ep.start_position))<.01
            if station is None:station=Station(method,dsname,scene,env.sim.pathfinder,maps,cam,geom)
            t=time.perf_counter()
            goal,offers=station.select(ep.object_category,start)
            assert len(offers)==len(station.categories.get(ep.object_category,()))
            if goal:assert any(o==goal['oid'] and p==goal['point'] and d is not None for o,p,d in offers)
            select_s=time.perf_counter()-t
            r=execute(env,station,goal,turn)
            # Cross-check original distance and start after the policy has finished.
            with gzip.open(E/'independent-category-nav-v1'/'episodes'/'habitat_snap'/dsname/(key+'.json.gz')) as f:
                ref=json.load(f)
            assert ref['category']==ep.object_category and np.allclose(start,ref['start'],atol=1e-5)
            assert initial==ref['initial'] or (initial is not None and ref['initial'] is not None and abs(initial-ref['initial'])<1.e-4)
            validate_run(r,initial)
            rec=dict(key=key,dataset=dsname,method=method,category=ep.object_category,start=start.tolist(),initial=initial,
                     offers=offers,goal=goal,selection_seconds=select_s,**r)
            atomic(out/(ep.episode_id+'.json.gz'),gzip.compress(json.dumps(rec,allow_nan=False,separators=(',',':')).encode(),2))
            print(key,method,r['success'],r['reason'],len(r['actions']),flush=True)

if __name__=='__main__':
    dsname,scene,phase,method=sys.argv[1:]
    root=ROOT/'locks'/method/dsname;root.mkdir(parents=True,exist_ok=True)
    with (root/(scene+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(dsname,scene,phase,method)
