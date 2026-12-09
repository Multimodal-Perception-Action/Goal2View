"""Evaluator-only start rotations for an independent terminal position and heading check."""
import gzip
import math
import sys
from pathlib import Path
import json
import numpy as np
from run import E,HERE,habitat,manifest,quat_rotate_vector
from run_scene import load_input,ObjectNavDatasetV1
from habitat_sim.utils.common import quat_from_coeffs
def main():
    output={}
    for d in ('hssd','mp3d'):
        config=('benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml' if d=='hssd'
                 else 'benchmark/nav/objectnav/objectnav_mp3d.yaml')
        angle=math.radians(habitat.get_config(config).habitat.simulator.turn_angle)
        poses={}
        for scene,ids in manifest(d)['full'].items():
            if d=='hssd':
                ds,*_=load_input('val',scene,set(ids))
            else:
                ds=ObjectNavDatasetV1()
                with gzip.open(E/'mp3d-objectnav-transfer-v1/data/val/content'/(scene+'.json.gz'),'rt') as f:
                    ds.from_json(f.read())
            for ep in ds.episodes:
                if ep.episode_id not in ids:continue
                q=quat_from_coeffs(np.asarray(ep.start_rotation))
                v=quat_rotate_vector(q,np.array([0.,0.,-1.]))
                poses[scene+'/'+ep.episode_id]=[ep.start_position,math.atan2(v[2],v[0])]
        assert len(poses)==sum(map(len,manifest(d)['full'].values()))
        output[d]=dict(step_angle=angle,poses=poses)
    (HERE/'terminal-starts.json').write_text(json.dumps(output))
if __name__=='__main__':main()
