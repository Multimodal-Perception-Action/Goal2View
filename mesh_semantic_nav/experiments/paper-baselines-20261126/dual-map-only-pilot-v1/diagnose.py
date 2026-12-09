"""Post-score diagnostic only. Live geometry and reference traces never reach the policy."""
import json
import math
import sys
import numpy as np
import habitat_sim
from world import ROOT, setup, rays, habitat
from map_policy import Travel


def main(dataset,scene):
    ds,cfg,maps,source,camera,archive = setup(dataset,scene)
    geom = rays(dataset,scene,source,maps)
    travel = Travel(ROOT/"maps"/dataset/scene)
    docs = []
    with habitat.Env(config=cfg,dataset=ds) as env:
        env.reset()
        pf = env.sim.pathfinder
        for ep in ds.episodes:
            key = scene+"/"+ep.episode_id
            result = json.loads((ROOT/"episodes"/dataset/(key+".json")).read_bytes())
            policy = result["policy"]
            ref = json.loads((archive/"runs"/(key+".json")).read_bytes())
            run = result["map_only"]
            check = policy["last_check"]
            stats = dict(key=key,dataset=dataset,old=ref["success"],new=run["success"],
                         reason=policy["reason"],stalls=policy["stalls"],checks=policy["checks"],
                         reference_first_plan=(ref.get("plans") or [None])[0],
                         map_first_plan=(policy["plans"] or [None])[0],plans=len(policy["plans"]))
            if check and policy["reason"]=="confirmed_visible_region":
                pose = np.array(check["pose"])
                pose[1] += camera[0]
                live,_ = geom.measure(pose,check["owner"],check["yaw"],camera[1],camera[2])
                stats.update(at_stop_live=int(round(live[0]*48)),at_stop_baked=check["visible"])
            if ref["success"] and not run["success"]:
                pos = np.asarray(run["positions"][-1],dtype="f4")
                stats["last_pose"] = pos.tolist()
                stats["last_plans"] = policy["plans"][-3:]
                stats["actions_tail"] = run["actions"][-14:]
                yaw = run["yaws"][-1]
                directions = []
                node = travel.localize(pos)
                for k in range(round(2*math.pi/travel.turn)):
                    h = yaw+k*travel.turn
                    end = pos+travel.step*np.array([math.cos(h),0,math.sin(h)])
                    replay = pf.try_step_no_sliding(pos,end.astype("f4"))
                    can_live = np.linalg.norm(replay[[0,2]]-end[[0,2]])<=.04
                    can_map = travel.walk(pos,end,node) is not None
                    directions.append([bool(can_live),bool(can_map)])
                stats["end_pose_actions_live_map"] = directions
                if policy["plans"]:
                    plan = habitat_sim.ShortestPath()
                    plan.requested_start = pos
                    plan.requested_end = np.array(policy["plans"][-1]["endpoint"],dtype="f4")
                    stats["end_to_last_goal_live_m"] = float(plan.geodesic_distance) if pf.find_path(plan) else None
            docs.append(stats)
    out = ROOT/"diagnostics"
    out.mkdir(exist_ok=True)
    (out/(dataset+"-"+scene+".json")).write_text(json.dumps(docs,indent=2,allow_nan=False))


if __name__=="__main__":
    main(*sys.argv[1:])
