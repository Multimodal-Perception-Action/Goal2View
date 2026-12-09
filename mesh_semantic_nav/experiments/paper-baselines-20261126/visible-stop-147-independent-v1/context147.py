import gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
E=ROOT.parent
sys.path.insert(0,str(E/'pool-planner-cross-v1'))
from common import atomic,seed
from run_scene import inputs,habitat,habitat_sim,finite
sys.path.insert(0,str(E/'mp3d-multifloor-v1'))
from surface import Surface
from nav3d import Navigator
def geometry(ds,scene,ids):
    dataset,cfg,maps,camera,geom=inputs(ds,scene,ids)
    cache=E/('mp3d-multifloor-v1' if ds=='mp3d' else 'hssd-surface-transfer-v1')/'cache'
    for category in {ep.object_category for ep in dataset.episodes}:
        assert (cache/scene/(category.replace('/','_')+'.npz')).is_file()
    return dataset,cfg,(maps,scene,geom[0],camera,cfg.habitat.simulator.forward_step_size,np.deg2rad(cfg.habitat.simulator.turn_angle),cache)
def archived(ds,key):
    folder='mp3d-multifloor-v1' if ds=='mp3d' else 'hssd-surface-transfer-v1'
    return json.loads((E/folder/'runs'/(key+'.json')).read_bytes())
def mapg(ds,key):
    p=E/'independent-mapg-bim-hov-v1/episodes/mapg'/ds/(key+'.json.gz')
    return json.loads(gzip.decompress(p.read_bytes()))
def reset(env,ep,key):
    env.current_episode=ep;env.seed(seed(key));env.reset()
def write(p,doc):
    atomic(p,gzip.compress(json.dumps(doc,allow_nan=False,separators=(',',':')).encode(),2))
