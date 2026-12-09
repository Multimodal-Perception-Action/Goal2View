"""Replay both old and reranked HSSD actions, measure actual STOP margin separately from predicted support."""
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from context_run import *

def groups():
    rows = [r for r in csvrows(PREV / "full-episodes.csv") if r["dataset"]=="hssd" and r["short_hit"]=="1"]
    return {m: [r["key"] for r in rows if float(r[m+"_length"]) > float(r["short_length"])+.001]
            for m in ("always","cond")}

def run(scene):
    import numpy as np
    from runtime import world, reset, habitat
    from diagnose import scorer
    cohorts = groups()
    ids = by_scene(sorted(set(cohorts["always"]+cohorts["cond"])))[scene]
    ds,cfg,_ = world("hssd",scene,ids)
    rows = []
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key = scene+"/"+ep.episode_id
            base = stored(REPAIR/"repair/hssd"/(key+".json.gz"))["methods"]["visibility"]
            always = stored(ALWAYS/"episodes/hssd"/(key+".json.gz"))
            cond = historical("hssd",key)
            met = {}
            refs = [v.agent_state.position for g in ep.goals for v in g.view_points]
            for tag,track in (("short",base),("always",always["run"])):
                reset(env,ep,key)
                score = scorer(env.sim.pathfinder,refs)
                plan_margin = .1-score(track["goal"])
                for i,a in enumerate(track["actions"]):
                    env.step(a)
                    assert np.linalg.norm(env.sim.get_agent_state().position-track["positions"][i+1])<.001
                official = env.get_metrics()
                assert env.episode_over and int(official["success"])==track["success"]
                observed = float(official["distance_to_goal"])
                assert abs(observed-track["final"])<.0001
                stop = track["actions"][-1]==0
                met[tag] = (plan_margin,.1-observed,stop)
            for m in cohorts:
                if key not in cohorts[m]: continue
                if m=="cond":
                    assert cond["trigger"] and cond["run"]["actions"]==always["run"]["actions"]
                a,b=met["short"],met["always"]
                t=always["run"]
                detail=always["detail"]
                rows.append(dict(key=key,version=m,old_success=base["success"],new_success=t["success"],
                    old_actual_m=base["length_m"],new_actual_m=t["length_m"],extra_actual_m=t["length_m"]-base["length_m"],
                    extra_plan_m=detail["extra_m"],old_support=detail["old_support"],new_support=detail["new_support"],
                    old_goal_margin_m=a[0],new_goal_margin_m=b[0],old_final_margin_m=a[1],new_final_margin_m=b[1],
                    margin_gain_m=b[1]-a[1],both_stop=a[2] and b[2]))
    assert rows
    save(ROOT/"diagnosis"/(scene+".json"),rows)

def collect():
    scenes=sorted(by_scene(sorted(set(sum(groups().values(),[])))))
    (ROOT/"logs").mkdir(exist_ok=True)
    def shard(s):
        with (ROOT/"logs"/("diag-"+s+".log")).open("a") as f:
            subprocess.run(["nice","-n","8","bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),
                            str(ROOT/"diagnosis.py"),s],check=True,stdout=f,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(12) as q: list(q.map(shard,scenes))
    rows=sum([json.loads((ROOT/"diagnosis"/(s+".json")).read_bytes()) for s in scenes],[])
    out={}
    for m,keys in groups().items():
        rr=[r for r in rows if r["version"]==m]; paired=[r for r in rr if r["both_stop"]]
        assert len(rr)==len(keys) and {r["key"] for r in rr}==set(keys)
        gain=[r["margin_gain_m"] for r in paired]
        out[m]=dict(n=len(rr),both_stop=len(paired),new_success=sum(r["new_success"] for r in rr),
            extra_actual_m=statistics.mean(r["extra_actual_m"] for r in rr),
            extra_plan_m=statistics.mean(r["extra_plan_m"] for r in rr),
            predicted_support_gain=statistics.mean(r["new_support"]-r["old_support"] for r in rr),
            mean_margin_gain_m=statistics.mean(gain),median_margin_gain_m=statistics.median(gain),
            margin_gain_over_mm=sum(x>.001 for x in gain),margin_loss_over_mm=sum(x<-.001 for x in gain),
            mean_plan_margin_gain_m=statistics.mean(r["new_goal_margin_m"]-r["old_goal_margin_m"] for r in rr))
    dump_csv(ROOT/"hssd-replay.csv",rows)
    save(ROOT/"diagnosis.json",out)
    print(out,flush=True)

if __name__=="__main__":
    collect() if len(sys.argv)==1 else run(sys.argv[1])

