import gzip
import json
import math
from pathlib import Path
import sys
import time
import os
if hasattr(os,'sched_getaffinity'):
    allowed=sorted(os.sched_getaffinity(0))
    pos=(os.getpid()*13)%len(allowed)
    os.sched_setaffinity(0,{allowed[pos],allowed[(pos+1)%len(allowed)]})
    os.nice(5)
import numpy as np

HERE=Path(__file__).resolve().parent
E=HERE.parent
sys.path[:0]=[str(E/'pool-planner-cross-v1'),str(E/'external-expert-stance-v1')]
from common import atomic, manifest, seed, validate_run
from run_scene import inputs, habitat, habitat_sim, finite, ShortestPathFollower, quat_rotate_vector
from experts import Experts

def run_episode(env,goal,method,turn):
    # ObjectNav discrete actions replace the household base velocity or EQA graph actions.
    # No docking-region lookup and no runtime semantic visibility check.
    threshold=.2 if method=='partnr' else .1
    follower=ShortestPathFollower(env.sim,threshold,return_one_hot=False,stop_on_error=False)
    pos=env.sim.get_agent_state().position
    positions=[pos.tolist()]
    actions=[]
    reason='step_limit'
    while not env.episode_over:
        action=0
        if goal is None:
            reason='no_proposal'
        else:
            state=env.sim.get_agent_state()
            pos=state.position
            target=np.array(goal['point'],'f4')
            if method=='partnr':
                arrived=np.linalg.norm((target-pos)[[0,2]])<threshold
            else:
                arrived=np.linalg.norm(target-pos)<threshold
            if arrived:
                f=quat_rotate_vector(state.rotation,np.array([0.,0.,-1.]))
                yaw=math.atan2(f[2],f[0])
                if method=='partnr':
                    center=goal['center']
                    wanted=math.atan2(center[2]-pos[2],center[0]-pos[0])
                else:
                    wanted=goal['yaw']
                delta=0. if wanted is None else math.atan2(math.sin(wanted-yaw),math.cos(wanted-yaw))
                tolerance=.45 if method=='partnr' else turn*.5+1e-5
                if abs(delta)<=tolerance:
                    reason='method_arrived'
                else:
                    action=3 if delta>0 else 2
            else:
                try:
                    action=int(follower.get_next_action(target) or 0)
                    if not action:reason='follower_end'
                except habitat_sim.errors.GreedyFollowerError:
                    reason='follower_failed'
        env.step(action)
        actions.append(action)
        positions.append(env.sim.get_agent_state().position.tolist())
    m=env.get_metrics()
    return dict(success=int(m['success']),spl=finite(m['spl']),final=finite(m['distance_to_goal']),actions=actions,
                positions=positions,length_m=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()),reason=reason)

def run(dsname,scene,phase,method):
    ids=manifest(dsname)[phase][scene]
    out=HERE/'episodes'/method/dsname/scene
    ids=[i for i in ids if not (out/(i+'.json.gz')).is_file()]
    if not ids:return
    ds,cfg,maps,cam,geom=inputs(dsname,scene,ids)
    turn=math.radians(cfg.habitat.simulator.turn_angle)
    with habitat.Env(config=cfg,dataset=ds) as env:
        experts=None
        for ep in ds.episodes:
            key=scene+'/'+ep.episode_id
            env.current_episode=ep
            env.seed(seed(key))
            env.reset()
            start=env.sim.get_agent_state().position.copy()
            assert np.linalg.norm(start-np.asarray(ep.start_position))<.01
            initial=finite(env.get_metrics()['distance_to_goal'])
            if experts is None:
                experts=Experts(HERE,dsname,scene,env.sim.pathfinder,maps,cam,geom)
            t=time.perf_counter()
            goal,offers=experts.select(method,ep.object_category,start)
            select_s=time.perf_counter()-t
            assert len(offers)==len(experts.categories.get(ep.object_category,()))
            if goal:
                assert any(o==goal['oid'] and xyz==goal['point'] and d is not None for o,xyz,d in offers)
            r=run_episode(env,goal,method,turn)
            validate_run(r,initial)
            rec=dict(key=key,dataset=dsname,method=method,category=ep.object_category,start=start.tolist(),
                     initial=initial,offers=offers,goal=goal,selection_seconds=select_s,**r)
            atomic(out/(ep.episode_id+'.json.gz'),gzip.compress(json.dumps(rec,allow_nan=False).encode(),2))
            print(key,method,'owners',len(offers),'goal',goal['oid'] if goal else None,r['success'],r['reason'],flush=True)

if __name__=='__main__':
    import fcntl
    dataset,scene,phase,method=sys.argv[1:]
    folder=HERE/'locks'/method/dataset
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/(scene+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(dataset,scene,phase,method)
