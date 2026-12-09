import json
import math
import sys
import numpy as np
from io_data import *
from runtime import world, reset, habitat, habitat_sim, pose_key, finite


def scorer(pf,refs):
    path=habitat_sim.MultiGoalShortestPath()
    path.requested_ends=np.asarray(refs,dtype="f4")
    cache={}
    def query(p):
        p=np.asarray(p,dtype="f4")
        k=p.tobytes()
        if k not in cache:
            path.requested_start=p
            cache[k]=float(path.geodesic_distance) if pf.find_path(path) else math.inf
        return cache[k]
    return query


def replay(env,ep,key,track,refs):
    reset(env,ep,key)
    origin=env.sim.get_agent_state().position.copy()
    goal=np.array(track["endpoint"],"f4") if track["endpoint"] is not None else None
    pf=env.sim.pathfinder
    chosen=scorer(pf,[goal]) if goal is not None else None
    q=scorer(pf,refs)
    goal_ref=q(goal) if goal is not None else math.inf
    distance=[];residual=[];poses=[];xyz=[]
    max_error=0.
    for t in range(len(track["actions"])+1):
        state=env.sim.get_agent_state()
        xyz.append(state.position.tolist())
        poses.append(pose_key(state))
        max_error=max(max_error,np.linalg.norm(state.position-track["positions"][t]))
        distance.append(q(state.position))
        residual.append(chosen(state.position) if chosen is not None else math.inf)
        if t<len(track["actions"]):
            env.step(track["actions"][t])
    met=env.get_metrics()
    assert max_error<.001 and int(met["success"])==track["success"] and env.episode_over,(key,max_error)
    assert finite(distance[-1])==finite(met["distance_to_goal"]) or abs(distance[-1]-met["distance_to_goal"])<.0001
    # A STOP at this tick can still be executed before the episode step limit.
    possible=[t for t,x in enumerate(distance[:-1]) if x<.1]
    first=possible[0] if possible else None
    prior={}; repeats=[]
    for t,k in enumerate(poses):
        if k in prior and t-prior[k]>0:
            repeats.append((t,t-prior[k]))
        prior[k]=t
    # Compare the repeated sequence of actions and physical states over the final few laps.
    a=track["actions"]
    period=None
    for k in range(2,min(61,len(a)//3+1)):
        if a[-k:]==a[-2*k:-k]==a[-3*k:-2*k] and all(poses[-i]==poses[-i-k]==poses[-i-2*k] for i in range(1,k+1)):
            period=k;break
    tail=np.array(xyz[-(period or 1):])
    return dict(success=track["success"],goal=track["endpoint"],final_position=xyz[-1],steps=len(a),last_action=a[-1],
                reason=track["reason"],goal_ref_m=finite(goal_ref),goal_margin_m=finite(.1-goal_ref),
                final_ref_m=finite(distance[-1]),final_goal_m=finite(residual[-1]),min_goal_m=finite(min(residual)),
                min_ref_m=finite(min(distance)),first_eligible_stop_tick=first,eligible_stop_ticks=len(possible),
                final_eligible=bool(distance[-1]<.1),final_period=period,period_span_m=float(np.linalg.norm(np.ptp(tail,axis=0))),
                repeated_poses=len(repeats),max_replay_error_m=float(max_error), actions=a,positions=xyz,
                ref_distances_m=[finite(x) for x in distance],goal_distances_m=[finite(x) for x in residual])


def run(scene):
    dsname="hssd"
    ids=[k.split("/")[1] for k in targets() if k.split("/")[0]==scene and not record_path("diagnosis",dsname,k).exists()]
    if not ids:return
    ds,cfg,_=world(dsname,scene,ids)
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            orig=read_record(dsname,key)
            refs=[v.agent_state.position for g in ep.goals for v in g.view_points]
            tracks={m:replay(env,ep,key,t,refs) for m,t in orig["pools"]["dual"]["methods"].items()}
            assert tracks["visibility"]["success"]==0 and tracks["visibility"]["goal_ref_m"]<.1
            store_record(record_path("diagnosis",dsname,key),dict(key=key,tracks=tracks,instance=orig["instance"]))
            print(key,tracks["visibility"]["first_eligible_stop_tick"],flush=True)


if __name__=="__main__":run(sys.argv[1])

