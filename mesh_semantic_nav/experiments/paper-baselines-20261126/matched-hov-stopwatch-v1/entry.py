"""Offline official-viewpoint entry scoring of saved trajectories; never feeds a policy."""
import csv
import gzip
import json
from pathlib import Path
import os
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from types import SimpleNamespace
D=Path(__file__).resolve().parent
E=D.parent

def job(scene,phase):
    sys.path[:0]=[str(E/"visibility-endpoint-v1"),str(E/"visibility-endpoint-v1/ray-deps"),str(E)]
    from evaluate import load_input
    import habitat
    from habitat.tasks.nav.nav import DistanceToGoal
    ds,sc,_,_=load_input("val",scene,set())
    keys=set((E/"frozen/smoke-ids.txt").read_text().splitlines()) if phase=="pilot" else None
    folder=D/"entry-native"/phase
    folder.mkdir(exist_ok=True,parents=True)
    target=folder/(scene+".json")
    if target.exists():return
    cfg=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",overrides=[
        "habitat.simulator.navmesh_include_static_objects=true","habitat.environment.iterator_options.shuffle=false",
        "habitat.simulator.scene_dataset="+str(sc),"habitat.simulator.habitat_sim_v0.gpu_device_id="+os.environ["VIS_GPU"]])
    rows=[]
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            if keys is not None and key not in keys:continue
            env.current_episode=ep
            env.reset()
            src=json.loads((E/"visibility-endpoint-v1/runs/val"/(key+".json")).read_bytes())
            hov=json.loads((E/"external-four-v1/runs/hovsg/full"/(key+".json")).read_bytes())
            with gzip.open(D/"runs"/(key+".json.gz"),"rt") as f:liverows=json.load(f)
            data={**{"grid_"+k:r for k,r in src.items()},"skeleton_original":hov,**liverows}
            for m,r in data.items():
                pts=np.asarray(r["positions"],dtype=np.float32)
                # Reproduce Habitat's position tolerance and stateful multigoal
                # path query, including every movement leading up to first entry.
                pose=SimpleNamespace(position=pts[0])
                replay=SimpleNamespace(get_agent_state=lambda:pose,geodesic_distance=env.sim.geodesic_distance)
                metric=DistanceToGoal(sim=replay,config=cfg.habitat.task.measurements.distance_to_goal)
                ep._shortest_path_cache=None
                metric.reset_metric(episode=ep)
                first=None
                for i,position in enumerate(pts):
                    if i:
                        pose.position=position
                        metric.update_metric(episode=ep)
                    if metric.get_metric()<.1:
                        first=int(i)
                        break
                assert not r["success"] or first is not None,(key,m)
                if "first_entry" in r:assert first==r["first_entry"],(key,m,first,r["first_entry"])
                rows.append(dict(key=key,method=m,first_entry=first,success=int(r["success"])))
    target.write_text(json.dumps(rows))
def main(phase):
    with (E/"external-four-v1/results/paired-1248.csv").open(encoding="utf-8-sig") as f:
        keys=[r["key"] for r in csv.DictReader(f)]
    if phase=="pilot":keys=(E/"frozen/smoke-ids.txt").read_text().splitlines()
    scenes=sorted({k.split("/")[0] for k in keys})
    def invoke(s):
        env=dict(os.environ,VIS_GPU=str([1,6,7][scenes.index(s)%3]))
        with (D/(phase+"-entry-"+s+".log")).open("a") as fp:
            subprocess.run([sys.executable,"-u",__file__,phase,s],check=True,env=env,cwd=os.environ["L"],stdout=fp,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(4) as pool:list(pool.map(invoke,scenes))
    rows=[r for s in scenes for r in json.loads((D/"entry-native"/phase/(s+".json")).read_bytes())]
    assert len(rows)==len(keys)*8 and len({(r["key"],r["method"]) for r in rows})==len(rows)
    folder=D/"results"/phase
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/"entry-episodes.csv").open("w",newline="",encoding="utf-8-sig") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report=[]
    for m in sorted({r["method"] for r in rows}):
        rr=[r for r in rows if r["method"]==m]
        reached=sum(r["first_entry"] is not None for r in rr)
        hits=sum(r["success"] for r in rr)
        report.append(dict(method=m,total=len(rr),entered=reached,success=hits,reach_rate=reached/len(rr),
                           stopped_successfully_given_entry=hits/reached if reached else None))
    (folder/"entry.json").write_text(json.dumps(report,indent=2))
    print("ENTRY PASS",phase,len(keys),flush=True)
if __name__=="__main__":
    if len(sys.argv)==3:job(sys.argv[2],sys.argv[1])
    else:main(sys.argv[1])

