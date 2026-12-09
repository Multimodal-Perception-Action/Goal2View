"""Keep the original first Habitat sensor view in the experiment owner's private local directory."""
from pathlib import Path
import os
import habitat
from PIL import Image
from cohort_io import scene_env,keys,reset
root=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier/component-probes")
root.mkdir(mode=0o700,exist_ok=True)
scene,ids=next(iter(keys("hssd","pilot").items()))
cfg,ds=scene_env("hssd",scene,ids[:1],0)
with habitat.Env(config=cfg,dataset=ds) as env:
    key,obs=reset(env,ds.episodes[0],scene)
    assert key=="102816036/24"
    path=root/"hssd-first.png"
    Image.fromarray(obs["rgb"][:,:,:3]).save(path)
    path.chmod(0o600)
    print(key,path.stat().st_size)
