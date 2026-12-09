"""Render actual frozen pilot starts without target viewpoints or expert trajectories."""
import gzip,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
E=ROOT.parent
OLD=E/"mp3d-objectnav-transfer-v1"
sys.path.insert(0,str(E/"visibility-endpoint-v1"))
from evaluate import load_input,habitat
from habitat.config import read_write
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1

for dataset in ("hssd","mp3d"):
    frozen=json.loads((ROOT/("freeze-"+dataset+".json")).read_bytes())["pilot"]
    for scene,ids in frozen.items():
        opts=["habitat.environment.iterator_options.shuffle=false","habitat.simulator.habitat_sim_v0.gpu_device_id=0"]
        if dataset=="hssd":
            ds,cfg_path,_,_=load_input("val",scene,set(ids))
            opts.extend(["habitat.simulator.navmesh_include_static_objects=true","habitat.simulator.scene_dataset="+str(cfg_path)])
            name="benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml"
        else:
            ds=ObjectNavDatasetV1()
            with gzip.open(OLD/"data/val/content"/(scene+".json.gz"),"rt") as f:ds.from_json(f.read())
            mesh=json.loads((OLD/"frozen/freeze.json").read_bytes())["meshes"][scene]
            for ep in ds.episodes:ep.scene_id=mesh
            name="benchmark/nav/objectnav/objectnav_mp3d.yaml"
        ds.episodes=[ep for ep in ds.episodes if ep.episode_id in ids]
        cfg=habitat.get_config(name,overrides=opts)
        sensors=cfg.habitat.simulator.agents.main_agent.sim_sensors
        from habitat.config.default_structured_configs import HabitatSimDepthSensorConfig
        with read_write(cfg):
            if "depth_sensor" not in sensors:sensors.depth_sensor=HabitatSimDepthSensorConfig()
            for key in ["rgb_sensor","depth_sensor"]:
                sensors[key].width=256
                sensors[key].height=256
            sensors.depth_sensor.hfov=sensors.rgb_sensor.hfov
            sensors.depth_sensor.position=sensors.rgb_sensor.position
            sensors.depth_sensor.normalize_depth=False
        dest=ROOT/"visual-starts"/dataset/scene
        dest.mkdir(parents=True,exist_ok=True)
        with habitat.Env(config=cfg,dataset=ds) as env:
            for ep in ds.episodes:
                env.current_episode=ep
                obs=env.reset()
                state=env.sim.get_agent_state()
                assert np.linalg.norm(state.position-ep.start_position)<.01
                rgb=np.asarray(obs["rgb"])[...,:3]
                z=np.asarray(obs["depth"]).squeeze()
                focal=128/np.tan(np.deg2rad(sensors.rgb_sensor.hfov)/2)
                yy,xx=np.indices(z.shape)
                radial=z*np.sqrt(1+((xx-127.5)/focal)**2+((yy-127.5)/focal)**2)
                floor=env.sim.pathfinder.get_topdown_view(.1,float(state.position[1]))
                assert floor.any() and rgb.std()>0 and z.max()>0
                np.savez_compressed(dest/(ep.episode_id+".npz"),rgb=rgb,depth_range_m=radial.astype("f4"),
                                    floor=floor,category=ep.object_category,position=state.position)
        print(dataset,scene,len(ds.episodes),flush=True)
