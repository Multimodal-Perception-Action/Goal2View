"""Exercise the official map on original first observations without goal coordinates."""
from pathlib import Path
import os, sys
import numpy as np
import habitat
from cohort_io import HERE, keys, reset, scene_env, store

W=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
sys.path.insert(0, str(W/"OpenFrontier-main"))
from mapping.wavemap import WaveMapper
from utils.transform import from_habitat_rotation, from_habitat_position, habitat_camera_intrinsic

records = []
for data in ("mp3d","hssd"):
    scene, ids = next(iter(keys(data,"pilot").items()))
    cfg, ds = scene_env(data,scene,ids[:1],0)
    with habitat.Env(config=cfg,dataset=ds) as env:
        key,obs = reset(env,ds.episodes[0],scene)
        cam = env.sim.get_agent_state().sensor_states["rgb"]
        T = np.eye(4)
        T[:3,:3] = from_habitat_rotation(cam.rotation)
        T[:3,3] = from_habitat_position(cam.position)
        intr = habitat_camera_intrinsic(cfg)
        K = intr.intrinsic_matrix
        mapper = WaveMapper(dict(min_cell_width=.05,width=intr.width,height=intr.height,
            fx=K[0,0],fy=K[1,1],cx=K[0,2],cy=K[1,2],min_range=.05,max_range=3.5,resolution=.1))
        mapper.insert_depth_to_buffer(obs["depth"].squeeze(-1),T)
        mapper.integrate_from_buffer()
        mapper.interpolate_occupancy_grid()
        grid = mapper.get_occupancy_grid()
        records.append(dict(data=data,key=key, points={k:len(v) for k,v in grid.items()}))
        assert records[-1]["points"]["free"]>0
        store(HERE/"wavemap-sensor-check.json",dict(episodes_executed=0,records=records))
        print(records[-1],flush=True)
        mapper.close()
