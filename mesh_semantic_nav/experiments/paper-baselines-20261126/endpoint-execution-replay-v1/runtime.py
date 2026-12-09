import math
import numpy as np
from io_data import *
from run_scene import inputs, habitat, habitat_sim, finite, quat_rotate_vector, execute as baseline_execute
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower


def world(dataset,scene,ids):
    ds,cfg,_,_,(rays,v,f)=inputs(dataset,scene,ids)
    # Exactly the bounding-box center used by the original endpoint executor.
    index=np.argsort(rays.owners,kind="stable")
    owners,counts=np.unique(rays.owners[index],return_counts=True)
    face_groups=dict(zip(owners,np.split(index,np.cumsum(counts)[:-1])))
    wanted = {read_record(dataset,scene+"/"+i)["instance"] for i in ids}
    centers={}
    for oid in wanted:
        if oid is not None:
            tri=v[f[face_groups[oid]]].reshape(-1,3)
            centers[oid]=(tri.min(0)+tri.max(0))/2
    return ds,cfg,centers


def reset(env,ep,key):
    env.current_episode=ep
    env.seed(seed(key))
    env.reset()
    assert np.linalg.norm(env.sim.get_agent_state().position-ep.start_position)<.01


def face_action(state,center,turn):
    vec=quat_rotate_vector(state.rotation,np.array([0.,0.,-1.]))
    rel=center-state.position
    delta=math.atan2(rel[2],rel[0])-math.atan2(vec[2],vec[0])
    delta=math.atan2(math.sin(delta),math.cos(delta))
    return (3 if delta>0 else 2) if abs(delta)>turn*.5+1e-5 else 0


def pose_key(state):
    vec=quat_rotate_vector(state.rotation,np.array([0.,0.,-1.]))
    yaw=math.atan2(vec[2],vec[0])
    return (*np.rint(state.position*1000).astype(int),round(math.cos(yaw),3),round(math.sin(yaw),3))

