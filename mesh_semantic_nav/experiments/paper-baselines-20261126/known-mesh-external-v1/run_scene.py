"""Closed-loop matched-instance experiment. Only this harness reads the scorer."""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
OLD = E / "mp3d-objectnav-transfer-v1"
sys.path[:0] = [str(E/"visibility-endpoint-v1"),str(E/"mp3d-multifloor-v1"),str(OLD)]
from evaluate import habitat, habitat_sim, load_input, SceneRays, finite
from habitat.config import read_write
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
from habitat_sim.utils.common import quat_rotate_vector
from surface import Surface
from endpoints import EndpointMap, capture_geometry, METHODS


def inputs(dataset, scene, ids):
    overrides = ["habitat.environment.iterator_options.shuffle=false"]
    if dataset == "hssd":
        ds, cfg_path, maps, source = load_input("val", scene, set(ids))
        overrides += ["habitat.simulator.navmesh_include_static_objects=true",
                      "habitat.simulator.scene_dataset="+str(cfg_path)]
        conf = "benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml"
        loader = lambda: SceneRays(source/"assembled/scenes"/(scene+".glb"),
                source/"habitat/scenes"/(scene+".scene_instance.json"),maps/(scene+".json"))
    else:
        import geometry
        f = json.loads((OLD/"frozen/freeze.json").read_bytes())
        ds=ObjectNavDatasetV1()
        with gzip.open(OLD/"data/val/content"/(scene+".json.gz"),"rt") as file:
            ds.from_json(file.read())
        for ep in ds.episodes:ep.scene_id=f["meshes"][scene]
        maps=OLD/"maps/known"
        loader=lambda:geometry.rays(scene)
        conf="benchmark/nav/objectnav/objectnav_mp3d.yaml"
    eps={ep.episode_id:ep for ep in ds.episodes}
    ds.episodes=[eps[i] for i in ids]
    cfg=habitat.get_config(conf,overrides=overrides)
    h=cfg.habitat
    assert h.task.measurements.success.success_distance==.1 and h.environment.max_episode_steps==500
    assert h.task.measurements.distance_to_goal.distance_to=="VIEW_POINTS"
    rgb=h.simulator.agents.main_agent.sim_sensors.rgb_sensor
    hf=np.deg2rad(rgb.hfov)
    cam=(rgb.position[1],hf,2*np.arctan(np.tan(hf/2)*rgb.height/rgb.width))
    with read_write(cfg):h.simulator.agents.main_agent.sim_sensors={}
    return ds,cfg,maps,cam,capture_geometry(loader)


def execute(env, goal, center, turn):
    follow=ShortestPathFollower(env.sim,.1,return_one_hot=False,stop_on_error=False)
    state=env.sim.get_agent_state()
    positions=[state.position.tolist()]
    acts=[]
    reason="step_limit"
    while not env.episode_over:
        action=0
        if goal is None:reason="no_endpoint"
        else:
            try:
                action=int(follow.get_next_action(np.array(goal,dtype="f4")) or 0)
            except habitat_sim.errors.GreedyFollowerError:
                reason="follower_no_action"
            if action==0 and reason!="follower_no_action":
                state=env.sim.get_agent_state()
                vec=quat_rotate_vector(state.rotation,np.array([0.,0.,-1.]))
                rel=center-state.position
                angle=math.atan2(rel[2],rel[0])-math.atan2(vec[2],vec[0])
                angle=math.atan2(math.sin(angle),math.cos(angle))
                if abs(angle)>turn*.5+1e-5:
                    action=3 if angle>0 else 2
                else:reason="face_target_and_stop"
        env.step(action)
        acts.append(action)
        positions.append(env.sim.get_agent_state().position.tolist())
    metrics=env.get_metrics()
    success,spl,final=int(metrics["success"]),finite(metrics["spl"]),finite(metrics["distance_to_goal"])
    assert success==int(acts[-1]==0 and final is not None and final<.1)
    length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
    return dict(success=success,spl=spl,final=final,reason=reason,endpoint=goal,actions=acts,
                positions=positions,length_m=length)


def run(dataset,scene,phase):
    manifest=json.loads((ROOT/("freeze-"+dataset+".json")).read_bytes())
    out=ROOT/"results"/dataset/scene
    out.mkdir(exist_ok=True,parents=True)
    ids=[i for i in manifest[phase][scene] if not (out/(i+".json")).exists()]
    if not ids:return
    ds,cfg,maps,cam,(rays,v,f)=inputs(dataset,scene,ids)
    h=cfg.habitat
    selector=None
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1)
            rows={}
            for method in METHODS:
                env.current_episode=ep
                env.seed(seed)
                env.reset()
                start=env.sim.get_agent_state().position
                assert np.linalg.norm(start-ep.start_position)<.01
                initial=finite(env.get_metrics()["distance_to_goal"])
                if selector is None:
                    surf=Surface(env.sim.pathfinder,maps,scene,rays,cam,h.simulator.forward_step_size,
                                 np.deg2rad(h.simulator.turn_angle),ROOT/"cache"/dataset)
                    fixed=int(hashlib.sha256(scene.encode()).hexdigest()[:8],16)
                    selector=EndpointMap(surf,v,f,fixed)
                if method==METHODS[0]:
                    oid,goals,pool=selector.choices(ep.object_category,start)
                rows[method]=execute(env,goals.get(method),selector.centers.get(oid),surf.turn)
                r=rows[method]
                if initial is not None and initial>0:
                    assert math.isclose(r["spl"],r["success"]*initial/max(initial,r["length_m"]),abs_tol=1e-4)
            row=dict(key=key,category=ep.object_category,instance=oid,pool=pool,initial=initial,methods=rows)
            dest=out/(ep.episode_id+".json")
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row,allow_nan=False))
            tmp.replace(dest)
            print(key,{m:r["success"] for m,r in rows.items()},flush=True)

if __name__=="__main__":run(*sys.argv[1:])
