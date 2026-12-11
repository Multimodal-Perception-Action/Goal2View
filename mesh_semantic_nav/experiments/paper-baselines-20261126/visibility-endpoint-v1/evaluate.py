"""Run native Habitat actions with frozen scoring. Only the evaluator handles official viewpoints."""
import csv
import gzip
import hashlib
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

OUT=Path(__file__).resolve().parent
E=OUT.parent
RELEASE=Path(os.environ["RELEASE"])
sys.path[:0]=[str(OUT/"ray-deps"),str(E),str(E/"official-run")]
import habitat
import habitat_sim
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
from paired_eval import read_episodes
from scene_scope import scoped_assets
from dual_map.hssd_policy import DualMapPolicy
from mesh_views import SceneRays
from policy import VisibilityPolicy

MODES=("original","select","stop","both")
def finite(v):
    return float(v) if math.isfinite(v) else None

def execute(env,ep,scene,mode,rays,maps,camera,features,cfg,check_archive):
    key=scene+"/"+ep.episode_id
    seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1)
    env.current_episode=ep;env.seed(seed);env.reset()
    p=np.asarray(env.sim.get_agent_state().position)
    assert np.linalg.norm(p-ep.start_position)<.01
    initial=finite(env.get_metrics()["distance_to_goal"])
    kw=dict(maps=maps,step_m=cfg.habitat.simulator.forward_step_size,turn_deg=cfg.habitat.simulator.turn_angle)
    if mode=="original":actor=DualMapPolicy(env.sim,scene,ep.object_category,**kw)
    else:actor=VisibilityPolicy(env.sim,scene,ep.object_category,rays=rays,camera=camera,features=features,
                               select=mode in ("select","both"),stop=mode in ("stop","both"),**kw)
    actions=[];positions=[p.tolist()];length=0.;start=time.monotonic()
    while not env.episode_over:
        a=actor.act().lower();env.step(a);actions.append(a)
        q=np.asarray(env.sim.get_agent_state().position);length+=float(np.linalg.norm(p-q))
        positions.append(q.tolist());p=q
    metrics=env.get_metrics()
    success=int(metrics["success"]);spl=finite(metrics["spl"]);final=finite(metrics["distance_to_goal"])
    assert success==int(actions[-1]=="stop" and final is not None and final<.1)
    if initial is not None and initial>0:assert abs(success*initial/max(initial,length)-spl)<1e-4
    else:assert spl is None
    row=dict(key=key,category=ep.object_category,method=mode,seed=seed,initial=initial,final=final,success=success,spl=spl,
        length_m=length,steps=len(actions),stop=actor.stop_reason,actions=actions,positions=positions,trace=actor.trace,
        selected_visible_cells=int(actor.good.sum()) if hasattr(actor,"good") else None,
        actual_visibility_stops=getattr(actor,"confirmations",0),terminal_turns=getattr(actor,"alignment_turns",0),
        veto=getattr(actor,"denied",0),fallbacks=getattr(actor,"fallbacks",0),seconds=time.monotonic()-start)
    if check_archive and mode=="original":
        archive=E/"official-run/paired-v1/full/dual"/(key+".json")
        if not archive.exists():archive=E/"official-run/input-audit"/scene/"undefined-runs/dual"/(ep.episode_id+".json")
        old=json.loads(archive.read_bytes())
        agree=old["actions"]==actions and np.array_equal(old["positions"],positions) and success==old["success"]
        assert agree and (spl==old["spl"] or abs(spl-old["spl"])<1e-6),key
        row["verified_archive"]=True
    return row

def load_input(split,scene,ids):
    if split=="blind":
        scratch=Path(os.environ["W"])/"visibility-endpoint-v1-blind"/scene
        assets=scratch/"native"
        maps=OUT/"blind/maps";src=scratch/"source"
        with zipfile.ZipFile(RELEASE/"hssd/objectnav/objectnav_hssd-hab_v0.2.5.zip") as z:
            doc=json.loads(gzip.decompress(z.read("train/content/"+scene+".json.gz")))
        doc["episodes"]=[e for e in doc["episodes"] if str(e["episode_id"]) in ids]
        ds=ObjectNavDatasetV1();ds.from_json(json.dumps(doc));sc=assets/"hssd-hab.scene_dataset_config.json"
        for ep in ds.episodes:
            assert ep.scene_id==scene
            ep.scene_dataset_config=str(sc)
    else:
        src=RELEASE/"hssd";maps=E/"dual_map/full_semantic_maps_v1"
        pilots=json.loads((E/"frozen/freeze.json").read_bytes())["smoke_scenes"]
        assets=E/"pilot-data/scene_datasets/hssd-hab" if scene in pilots else scoped_assets(scene)
        ds,sc=read_episodes(E,RELEASE,SimpleNamespace(scene=scene,split="full",only=None,assets=assets))
    return ds,sc,maps,src

def run(split,scene):
    with (E/"hov-dual-replay-v1/discordant_71.csv").open(encoding="utf-8-sig") as f:
        diagnostic={r["key"] for r in csv.DictReader(f)}
    ids=set(json.loads((OUT/"blind/tasks.json").read_bytes())[scene]) if split=="blind" else set()
    ds,sc,maps,src=load_input(split,scene,ids)
    folder=OUT/"runs"/("blind" if split=="blind" else "val")/scene
    folder.mkdir(exist_ok=True,parents=True)
    eps=[e for e in ds.episodes if split!="pilot" or scene+"/"+e.episode_id in diagnostic]
    if all((folder/(ep.episode_id+".json")).exists() for ep in eps):return
    assert habitat_sim.__version__=="0.2.5"
    cfg=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",overrides=[
        "habitat.simulator.navmesh_include_static_objects=true","habitat.environment.iterator_options.shuffle=false",
        "habitat.simulator.scene_dataset="+str(sc),"habitat.simulator.habitat_sim_v0.gpu_device_id="+os.environ.get("VIS_GPU","1")])
    assert cfg.habitat.task.measurements.success.success_distance==.1 and cfg.habitat.environment.max_episode_steps==500
    assert cfg.habitat.task.measurements.distance_to_goal.distance_to=="VIEW_POINTS"
    rgb=cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor
    assert np.allclose(rgb.orientation,[0,0,0]) and np.allclose([rgb.position[0],rgb.position[2]],[0,0])
    hfov=np.deg2rad(rgb.hfov)
    camera=(rgb.position[1],hfov,2*np.arctan(np.tan(hfov/2)*rgb.height/rgb.width))
    rays=SceneRays(src/"assembled/scenes"/(scene+".glb"),src/"habitat/scenes"/(scene+".scene_instance.json"),maps/(scene+".json"))
    features={}
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in eps:
            dest=folder/(ep.episode_id+".json")
            if dest.is_file():continue
            rows={m:execute(env,ep,scene,m,rays,maps,camera,features,cfg,split!="blind") for m in MODES}
            assert len({r["initial"] for r in rows.values()})==1
            tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(rows,allow_nan=False));tmp.replace(dest)
            print("DONE",split,scene,ep.episode_id,[r["success"] for r in rows.values()],flush=True)
if __name__=="__main__":run(*sys.argv[1:3])
