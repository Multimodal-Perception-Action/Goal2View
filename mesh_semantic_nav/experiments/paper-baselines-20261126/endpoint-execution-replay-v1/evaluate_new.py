import math
import sys
import numpy as np
from io_data import *
from runtime import world, reset, habitat, habitat_sim, finite, quat_rotate_vector, face_action, ShortestPathFollower
from cycle_stop import CycleStop


def execute_new(env,goal,center,step,turn):
    follow=ShortestPathFollower(env.sim,.1,return_one_hot=False,stop_on_error=False)
    stop=CycleStop(step,turn)
    positions=[env.sim.get_agent_state().position.tolist()]
    actions=[]
    reason="step_limit"
    latched_at=None
    while not env.episode_over:
        state=env.sim.get_agent_state()
        action=0
        if goal is None:
            reason="no_endpoint"
        else:
            vec=quat_rotate_vector(state.rotation,np.array([0.,0.,-1.]))
            pose=(*state.position.tolist(),float(vec[0]),float(vec[2]))
            residual=float(np.linalg.norm(state.position-goal))
            finish=stop.observe(pose,residual,actions[-1] if actions else None)
            if finish:
                if latched_at is None:
                    latched_at=len(actions)
                action=face_action(state,center,turn)
                if not action:reason="repeated_near_goal_cycle_face_and_stop"
            else:
                try:
                    action=int(follow.get_next_action(goal) or 0)
                    if not action:
                        action=face_action(state,center,turn)
                        if not action:reason="face_target_and_stop"
                except habitat_sim.errors.GreedyFollowerError:
                    reason="follower_no_action"
        env.step(action)
        actions.append(action)
        positions.append(env.sim.get_agent_state().position.tolist())
    m=env.get_metrics()
    return dict(success=int(m["success"]),spl=finite(m["spl"]),final=finite(m["distance_to_goal"]),
                length_m=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()),reason=reason,
                actions=actions,positions=positions,goal=None if goal is None else goal.tolist(),
                latch_tick=latched_at,detected_period=stop.period)


def run(dsname,scene,phase):
    ids=[i for i in experiment_ids(dsname,phase)[scene] if not record_path("repair",dsname,scene+"/"+i).exists()]
    if not ids:return
    ds,cfg,centers=world(dsname,scene,ids)
    simcfg=cfg.habitat.simulator
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            orig=read_record(dsname,key)
            pool=orig["pools"]["dual"]
            runs={}
            for m,old in pool["methods"].items():
                reset(env,ep,key)
                initial=finite(env.get_metrics()["distance_to_goal"])
                assert initial==orig["initial"]
                goal=old["endpoint"]
                if goal is not None: goal=np.asarray(goal,"f4")
                run=execute_new(env,goal,centers.get(orig["instance"]),simcfg.forward_step_size,
                                math.radians(simcfg.turn_angle))
                validate_run(run,initial)
                t=run["latch_tick"]
                compare=len(old["actions"]) if t is None else t
                assert run["actions"][:compare]==old["actions"][:compare], (key,m,"pre-intervention actions")
                assert np.allclose(run["positions"][:compare+1],old["positions"][:compare+1],atol=.001,rtol=0)
                if t is None:
                    assert run["actions"]==old["actions"] and run["success"]==old["success"]
                assert run["goal"]==old["endpoint"]
                runs[m]=run
            store_record(record_path("repair",dsname,key), dict(key=key,category=orig["category"],initial=initial,
                         instance=orig["instance"],candidate_digest=pool["digest"],methods=runs))
            print(key,{m:r["success"] for m,r in runs.items()},flush=True)


if __name__=="__main__":run(*sys.argv[1:])

