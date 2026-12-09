"""Open-loop FloVerse feasibility, using published planner weights on real frozen starts."""
import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
repo=ROOT/"sources/FloVerse"
sys.path[:0]=list(map(str,[ROOT/"deps/portable",ROOT/"deps/flo",ROOT/"sources/OpenAI-CLIP",ROOT/"sources/diffusion_policy",repo]))
import torch
import numpy as np
from PIL import Image
from omegaconf import OmegaConf
import torchvision.transforms as T
import clip
from clip.model import build_model
from model import Planner,Refiner
torch.set_num_threads(3)
config=OmegaConf.load(repo/"config/floverse.yaml")
config.camera_intrinsics.camera_fx=config.camera_intrinsics.camera_fy=128.
device=torch.device("cpu")
def weights(name):
    d=torch.load(ROOT/"weights"/(name+".pth"),map_location="cpu",weights_only=True,mmap=True)
    return {k.removeprefix("module."):v for k,v in d.items()}
d=weights("planner")
encoder={k.removeprefix("clip_encoder."):v for k,v in d.items() if k.startswith("clip_encoder.")}
assert encoder and "visual.conv1.weight" in encoder
# The official checkpoint contains CLIP. This avoids downloading identical weights.
clip.load=lambda name:(build_model(dict(encoder)).float().eval(),None)
planner=Planner(config)
planner.load_state_dict(d,strict=True)
planner=planner.float().eval()
ref=Refiner(config)
ref.load_state_dict(weights("refiner"),strict=True)
ref=ref.float().eval()
convert=T.ToTensor()
out=ROOT/"floverse-openloop"
out.mkdir(exist_ok=True)
for dataset in ("hssd","mp3d"):
    records=[]
    for f in sorted((ROOT/"visual-starts"/dataset).glob("*/*.npz")):
        with np.load(f) as data:
            rgb=Image.fromarray(data["rgb"]).resize((96,96),Image.Resampling.LANCZOS)
            dep=Image.fromarray((np.clip(data["depth_range_m"],0,10)*25.5).astype("u1"))
            dp=convert(dep.resize((96,96),Image.Resampling.NEAREST))
            floor=convert(Image.fromarray(data["floor"].astype("u1")*255).resize((96,96),Image.Resampling.BILINEAR))[None]
            category=str(data["category"])
            raw=torch.from_numpy(np.array(dep)).float()[None,None]
        key=f.parent.name+"/"+f.stem
        seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)
        torch.manual_seed(seed)
        with torch.inference_mode():
            plan=planner.inference(convert(rgb)[None,None].repeat(1,8,1,1,1),
                dp[None,None].repeat(1,8,1,1,1),torch.zeros((1,8,2)),floor,None,None,[category])
            refined=ref.inference(plan,raw)
        assert tuple(plan.shape)==(1,16,2) and tuple(refined.shape)==tuple(plan.shape)
        assert torch.isfinite(plan).all() and torch.isfinite(refined).all()
        row=dict(key=key,category=category,seed=seed,plan=plan[0].tolist(),refined=refined[0].tolist())
        records.append(row)
        print(dataset,key,flush=True)
    assert len(records)==12
    (out/(dataset+".json")).write_text(json.dumps(records,indent=2))
